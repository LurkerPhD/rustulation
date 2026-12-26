//! Pure-Rust bidirectional `SystemPass` transformations (zero third-party solver deps).
//!
//! All passes operate strictly on `ReducedSystem` / `SystemSolution` via `RecoveryStack`,
//! leaving `PhysicalSystem` untouched for exact reaction recovery (§4.3):
//! - `ExpandSymmetryPass` (`pass.expand_symmetry`)
//! - `LocalFrameRotationPass` (`pass.local_frame_rotation`)
//! - `AutoSpcPass` (`pass.auto_spc`)
//! - `PenaltyConstraintPass` (`constraint.penalty`)
//! - `LagrangeConstraintPass` (`constraint.lagrange`)
//! - `EquilibrationScalingPass` (`pass.equilibration_scaling`)
//! - `ReorderingPass` (`pass.reordering` — deterministic Reverse Cuthill-McKee)
//! - `VerifyMatrixPass` (`pass.verify_matrix`)

use std::collections::{BTreeSet, VecDeque};
use std::sync::{Arc, Mutex};

use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage};
use kernel::plugin::{
    CommSideEffect, ExpectedDefiniteness, NeedsPivoting, PluginDescriptor, PluginLifecycle,
    Symmetry, ThreadSafety, KERNEL_PROTOCOL_VERSION,
};
use kernel::telemetry::{
    DiagnosticError, ErrorCode, ErrorDomain, Event, EventKind, EventSink, KernelResult, Suggestion,
};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use kits::variational::case::{ConstraintRowKind, ConstraintSet};
use kits::variational::dof::{ConstraintId, DofKind, DofLayout, DofLayoutBuilder, DofOwner};
use kits::variational::mesh::MeshIR;
use kits::variational::system::{
    compute_penalty_multipliers, ReducedSystem, SystemPass, SystemSolution, UndoPayload, UndoToken,
};
use serde::{Deserialize, Serialize};

use crate::spc::CONSTRAINT_PASS_SLOT;

/// Canonical plugin slot name for general algebraic system passes.
pub const SYSTEM_PASS_SLOT: &str = "system_pass";

pub const PASS_EXPAND_SYMMETRY_ID: &str = "pass.expand_symmetry";
pub const PASS_LOCAL_FRAME_ROTATION_ID: &str = "pass.local_frame_rotation";
pub const PASS_AUTO_SPC_ID: &str = "pass.auto_spc";
pub const CONSTRAINT_PENALTY_ID: &str = "constraint.penalty";
pub const CONSTRAINT_LAGRANGE_ID: &str = "constraint.lagrange";
pub const PASS_EQUILIBRATION_SCALING_ID: &str = "pass.equilibration_scaling";
pub const PASS_REORDERING_ID: &str = "pass.reordering";
pub const PASS_VERIFY_MATRIX_ID: &str = "pass.verify_matrix";

fn make_pass_descriptor(
    id: &str,
    slot: &str,
    description: &str,
    param_schema: serde_json::Value,
    read_slots: &[&str],
    write_slots: &[&str],
) -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(id, slot, env!("CARGO_PKG_VERSION"), description);
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = param_schema;
    desc.provides = vec![slot.to_string(), id.to_string()];
    desc.deterministic = true;
    desc.read_slots = read_slots.iter().map(|s| (*s).to_string()).collect();
    desc.write_slots = write_slots.iter().map(|s| (*s).to_string()).collect();
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

pub fn expand_symmetry_descriptor() -> PluginDescriptor {
    make_pass_descriptor(
        PASS_EXPAND_SYMMETRY_ID,
        SYSTEM_PASS_SLOT,
        "Explicitly expands SymmetricLower/SymmetricUpper storage to MatrixStorage::General (§3.2)",
        serde_json::json!({ "type": "object", "properties": {}, "additionalProperties": false }),
        &["reduced_system"],
        &["reduced_system", "recovery_stack"],
    )
}

pub fn local_frame_rotation_descriptor() -> PluginDescriptor {
    make_pass_descriptor(
        PASS_LOCAL_FRAME_ROTATION_ID,
        SYSTEM_PASS_SLOT,
        "Orthogonal nodal local coordinate frame rotation pass (K' = T^T K T, f' = T^T f; u = T u')",
        serde_json::json!({
            "type": "object",
            "properties": {
                "orthogonality_tol": { "type": "number", "minimum": 0.0, "default": 1e-10 }
            },
            "additionalProperties": false
        }),
        &["reduced_system"],
        &["reduced_system", "recovery_stack"],
    )
}

pub fn auto_spc_descriptor() -> PluginDescriptor {
    make_pass_descriptor(
        PASS_AUTO_SPC_ID,
        SYSTEM_PASS_SLOT,
        "Automatic single-point constraint pass fixing zero/near-zero diagonal DOFs with diagnostics",
        serde_json::json!({
            "type": "object",
            "properties": {
                "diag_tol": { "type": "number", "minimum": 0.0, "default": 1e-12 }
            },
            "additionalProperties": false
        }),
        &["reduced_system"],
        &["reduced_system", "recovery_stack"],
    )
}

pub fn penalty_constraint_descriptor() -> PluginDescriptor {
    make_pass_descriptor(
        CONSTRAINT_PENALTY_ID,
        CONSTRAINT_PASS_SLOT,
        "Penalty method general linear constraint pass (K + alpha C^T C, f + alpha C^T g, lambda = alpha(Cu - g))",
        serde_json::json!({
            "type": "object",
            "properties": {
                "alpha": { "type": "number", "exclusiveMinimum": 0.0 },
                "cond_warn_threshold": { "type": "number", "minimum": 1.0, "default": 1e8 }
            },
            "required": ["alpha"],
            "additionalProperties": false
        }),
        &["reduced_system", "constraints"],
        &["reduced_system", "recovery_stack"],
    )
}

pub fn lagrange_constraint_descriptor() -> PluginDescriptor {
    make_pass_descriptor(
        CONSTRAINT_LAGRANGE_ID,
        CONSTRAINT_PASS_SLOT,
        "Exact Lagrange multiplier saddle-point constraint pass ([K C^T; C 0] [u; lambda] = [f; g])",
        serde_json::json!({
            "type": "object",
            "properties": {
                "dependence_tol": { "type": "number", "minimum": 0.0, "default": 1e-10 }
            },
            "additionalProperties": false
        }),
        &["reduced_system", "constraints"],
        &["reduced_system", "recovery_stack"],
    )
}

pub fn equilibration_scaling_descriptor() -> PluginDescriptor {
    make_pass_descriptor(
        PASS_EQUILIBRATION_SCALING_ID,
        SYSTEM_PASS_SLOT,
        "Symmetric diagonal equilibration scaling pass (D K D y = D f, u = D y)",
        serde_json::json!({
            "type": "object",
            "properties": {
                "min_diag": { "type": "number", "minimum": 0.0, "default": 1e-30 }
            },
            "additionalProperties": false
        }),
        &["reduced_system"],
        &["reduced_system", "recovery_stack"],
    )
}

pub fn reordering_descriptor() -> PluginDescriptor {
    make_pass_descriptor(
        PASS_REORDERING_ID,
        SYSTEM_PASS_SLOT,
        "Deterministic Reverse Cuthill-McKee (RCM) bandwidth-reducing symmetric permutation pass",
        serde_json::json!({ "type": "object", "properties": {}, "additionalProperties": false }),
        &["reduced_system"],
        &["reduced_system", "recovery_stack"],
    )
}

pub fn verify_matrix_descriptor() -> PluginDescriptor {
    make_pass_descriptor(
        PASS_VERIFY_MATRIX_ID,
        SYSTEM_PASS_SLOT,
        "Non-mutating matrix verification pass checking finiteness, symmetry, zero diagonals, and condition indicator",
        serde_json::json!({
            "type": "object",
            "properties": {
                "require_symmetric": { "type": "boolean", "default": false },
                "symmetry_tol": { "type": "number", "minimum": 0.0, "default": 1e-12 },
                "zero_diag_tol": { "type": "number", "minimum": 0.0, "default": 1e-15 },
                "reject_zero_diagonal": { "type": "boolean", "default": false }
            },
            "additionalProperties": false
        }),
        &["reduced_system"],
        &[],
    )
}

fn validate_reduced_system(pass_id: &str, sys: &ReducedSystem) -> KernelResult<usize> {
    if sys.matrix.device() != DeviceKind::Cpu {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::UNSUPPORTED_DEVICE,
            format!("{} supports CPU only, got {:?}", pass_id, sys.matrix.device()),
        ));
    }
    if sys.properties.device != sys.matrix.device() {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::DEVICE_MISMATCH,
            format!(
                "{}: properties device {:?} != matrix device {:?}",
                pass_id,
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
                "{}: inconsistent dimensions (matrix {}x{}, rhs {}, active {})",
                pass_id,
                n,
                sys.matrix.ncols(),
                sys.rhs.len(),
                sys.active_dof_count
            ),
        ));
    }
    if let Some((idx, &v)) = sys
        .matrix
        .values()
        .iter()
        .enumerate()
        .find(|(_, v)| !v.is_finite())
    {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            format!("{}: non-finite matrix value ({}) at index {}", pass_id, v, idx),
        )
        .with_context_usize("csc_value_index", idx));
    }
    if let Some((idx, &v)) = sys.rhs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            format!("{}: non-finite RHS entry ({}) at index {}", pass_id, v, idx),
        )
        .with_context_usize("index", idx));
    }
    Ok(n)
}

fn validate_backward_token(
    pass_id: &str,
    sol: &SystemSolution,
    token: &UndoToken,
) -> KernelResult<()> {
    if token.pass_id != pass_id {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::UndoTokenMismatch,
            format!("UndoToken pass_id '{}' does not match '{}'", token.pass_id, pass_id),
        ));
    }
    if sol.subcase_id != token.subcase_id {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::UndoTokenMismatch,
            format!(
                "UndoToken for '{}' belongs to subcase {}, cannot recover subcase {}",
                pass_id, token.subcase_id, sol.subcase_id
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
            format!("UndoToken version mismatch in '{}'", pass_id),
        ));
    }
    if let Some((idx, &v)) = sol.u.iter().enumerate().find(|(_, v)| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            format!("{}: non-finite solution value ({}) at index {}", pass_id, v, idx),
        )
        .with_context_usize("index", idx));
    }
    Ok(())
}

fn extract_diagonal(matrix: &CscMatrix) -> Vec<f64> {
    let n = matrix.nrows();
    let mut diag = vec![0.0; n];
    for j in 0..n {
        let start = matrix.col_ptrs()[j];
        let end = matrix.col_ptrs()[j + 1];
        let rows = &matrix.row_indices()[start..end];
        if let Ok(offset) = rows.binary_search(&j) {
            diag[j] = matrix.values()[start + offset];
        }
    }
    diag
}

fn lookup_csc_entry(matrix: &CscMatrix, row: usize, col: usize) -> f64 {
    let start = matrix.col_ptrs()[col];
    let end = matrix.col_ptrs()[col + 1];
    let rows = &matrix.row_indices()[start..end];
    match rows.binary_search(&row) {
        Ok(offset) => matrix.values()[start + offset],
        Err(_) => 0.0,
    }
}

fn lookup_symmetric_entry(matrix: &CscMatrix, i: usize, j: usize) -> f64 {
    match matrix.storage() {
        MatrixStorage::General => lookup_csc_entry(matrix, i, j),
        MatrixStorage::SymmetricLower => {
            let (r, c) = if i >= j { (i, j) } else { (j, i) };
            lookup_csc_entry(matrix, r, c)
        }
        MatrixStorage::SymmetricUpper => {
            let (r, c) = if i <= j { (i, j) } else { (j, i) };
            lookup_csc_entry(matrix, r, c)
        }
    }
}

/// Cyclic Jacobi eigendecomposition for an `m x m` (`m <= 3`) symmetric matrix.
/// Returns `(eigenvalues, eigenvectors_columns)` where `vecs[row][mode]`.
fn symmetric_eigen_small(a_in: &[[f64; 3]; 3], m: usize) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut a = *a_in;
    let mut v = [[0.0; 3]; 3];
    for i in 0..m {
        v[i][i] = 1.0;
    }
    for _sweep in 0..60 {
        let mut max_off = 0.0_f64;
        for p in 0..m {
            for q in (p + 1)..m {
                max_off = max_off.max(a[p][q].abs());
            }
        }
        if max_off <= 1e-15 * (0..m).map(|i| a[i][i].abs()).fold(1.0_f64, f64::max) {
            break;
        }
        for p in 0..m {
            for q in (p + 1)..m {
                let apq = a[p][q];
                if apq.abs() < 1e-30 {
                    continue;
                }
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;
                for r in 0..m {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r][p];
                    let arq = a[r][q];
                    a[r][p] = c * arp - s * arq;
                    a[p][r] = a[r][p];
                    a[r][q] = s * arp + c * arq;
                    a[q][r] = a[r][q];
                }
                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for r in 0..m {
                    let vrp = v[r][p];
                    let vrq = v[r][q];
                    v[r][p] = c * vrp - s * vrq;
                    v[r][q] = s * vrp + c * vrq;
                }
            }
        }
    }
    let mut eigs = [0.0; 3];
    for i in 0..m {
        eigs[i] = a[i][i];
    }
    (eigs, v)
}

fn build_constraint_blocks_from_set(
    cset: &ConstraintSet,
    layout: &DofLayout,
) -> KernelResult<(Option<(CscMatrix, Vec<f64>)>, Option<(CscMatrix, Vec<f64>)>)> {
    let n = layout.num_dofs();
    let mut s_triplets = Vec::new();
    let mut g_s = Vec::new();
    let mut m_triplets = Vec::new();
    let mut g_m = Vec::new();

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
            match layout.node_dof(term.node, term.dof) {
                Some(dof_idx) => {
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
        Some((
            CscMatrix::from_triplets(g_s.len(), n, MatrixStorage::General, &s_triplets)?,
            g_s,
        ))
    };
    let mpc = if g_m.is_empty() {
        None
    } else {
        Some((
            CscMatrix::from_triplets(g_m.len(), n, MatrixStorage::General, &m_triplets)?,
            g_m,
        ))
    };
    Ok((support, mpc))
}

// ============================================================================
// 1. ExpandSymmetryPass (`pass.expand_symmetry`)
// ============================================================================

#[derive(Debug, Clone, Copy)]
struct ExpandSymmetryUndo {
    dim: usize,
}

/// Explicitly expands `SymmetricLower` / `SymmetricUpper` CSC matrices into
/// `MatrixStorage::General` per §3.2 (required before `solver.faer_lu` or `solver.gmres`).
#[derive(Debug, Default, Clone, Copy)]
pub struct ExpandSymmetryPass;

impl ExpandSymmetryPass {
    pub fn new() -> Self {
        Self
    }

    pub fn descriptor(&self) -> PluginDescriptor {
        expand_symmetry_descriptor()
    }
}

impl SystemPass for ExpandSymmetryPass {
    fn id(&self) -> &str {
        PASS_EXPAND_SYMMETRY_ID
    }

    fn forward(&self, mut sys: ReducedSystem) -> KernelResult<(ReducedSystem, UndoToken)> {
        let n = validate_reduced_system(self.id(), &sys)?;
        let before_versions = sys.versions;

        let after_versions = if sys.matrix.storage() == MatrixStorage::General {
            before_versions
        } else {
            sys.matrix = sys.matrix.expand_to_general()?;
            sys.properties.storage = MatrixStorage::General;
            // Expanding half-triangle storage changes the CSC sparsity pattern (§3.2/§3.3).
            before_versions.bump_pattern()
        };

        sys.versions = after_versions;
        let token = UndoToken {
            pass_id: self.id().to_string(),
            before_versions,
            after_versions,
            subcase_id: sys.subcase_id,
            payload: UndoPayload::Custom(Arc::new(ExpandSymmetryUndo { dim: n })),
        };
        Ok((sys, token))
    }

    fn backward(&self, mut sol: SystemSolution, token: &UndoToken) -> KernelResult<SystemSolution> {
        validate_backward_token(self.id(), &sol, token)?;
        let undo = match &token.payload {
            UndoPayload::Custom(any) => any.downcast_ref::<ExpandSymmetryUndo>().ok_or_else(|| {
                domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    "UndoToken payload mismatch in ExpandSymmetryPass",
                )
            })?,
            _ => {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    "UndoToken payload mismatch in ExpandSymmetryPass",
                ));
            }
        };
        if sol.u.len() != undo.dim {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                format!(
                    "ExpandSymmetryPass solution length {} != expected {}",
                    sol.u.len(),
                    undo.dim
                ),
            ));
        }
        sol.versions = token.before_versions;
        Ok(sol)
    }
}

// ============================================================================
// 2. LocalFrameRotationPass (`pass.local_frame_rotation`)
// ============================================================================

/// Orthogonal nodal coordinate frame rotation pass (`K' = T^T K T`, `f' = T^T f`; `u = T u'`).
///
/// ## Coordinate-Frame Invariant (NASTRAN `CD` Convention)
/// - Each block `(dofs, R_row_major)` defines `u_global[dofs] = Q * u_local[dofs]` with
///   `Q^T Q = I`, where `Q` is stored row-major and its columns are the orthonormal local
///   basis vectors `[e1, e2, e3]` returned by `LocalFrame::basis_at(coord)`
///   (`Q[row][col] = basis[col][row]`).
/// - `forward` rotates global stiffness and external loads into nodal local `CD` coordinates
///   (`K_loc = T^T K_glob T`, `f_loc = T^T f_glob`), preserving symmetry, SPD structure, and
///   `MatrixStorage`.
/// - Downstream constraint passes (`C_s` SPCs and `C_m` MPCs/RBE2) operate directly in nodal
///   local `CD` coordinates (`C_s u_loc = g_s`, `C_m u_loc = g_m`).
/// - `backward` unwinds solved displacements back to global Cartesian coordinates (`u_glob = T u_loc`).
/// - Reaction recovery in local `CD` space uses `f_int_loc = T^T f_int_glob`, `f_ext_loc = T^T f_ext_glob`,
///   `R_s_loc = (f_int_loc - f_ext_loc) + C_m^T lambda_m`, and rotates support reactions/moments
///   back to global Cartesian coordinates via `R_s_glob = T * R_s_loc` (`local_to_global`).
#[derive(Debug, Clone, PartialEq)]
pub struct LocalFrameRotationPass {
    blocks: Vec<(Vec<usize>, Vec<f64>)>,
}

impl LocalFrameRotationPass {
    /// Constructs a validated rotation pass checking orthogonality `||R^T R - I||_inf <= 1e-10`
    /// and disjointness of DOF blocks.
    pub fn try_new(blocks: Vec<(Vec<usize>, Vec<f64>)>) -> KernelResult<Self> {
        Self::with_tolerance(blocks, 1e-10)
    }

    /// Constructs a validated rotation pass with a custom orthogonality tolerance.
    pub fn with_tolerance(
        blocks: Vec<(Vec<usize>, Vec<f64>)>,
        orthogonality_tol: f64,
    ) -> KernelResult<Self> {
        if !orthogonality_tol.is_finite() || orthogonality_tol < 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "orthogonality_tol must be finite and non-negative",
            ));
        }
        let mut seen = BTreeSet::new();
        for (b_idx, (dofs, r)) in blocks.iter().enumerate() {
            let k = dofs.len();
            if k == 0 {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Rotation block {} has empty DOF list", b_idx),
                ));
            }
            if r.len() != k * k {
                return Err(DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::INVALID_ARGUMENT,
                    format!(
                        "Rotation block {} matrix length {} != {}^2",
                        b_idx,
                        r.len(),
                        k
                    ),
                ));
            }
            if r.iter().any(|v| !v.is_finite()) {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    format!("Non-finite entry in rotation block {}", b_idx),
                ));
            }
            for &d in dofs {
                if !seen.insert(d) {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!("DOF {} appears in multiple rotation blocks", d),
                    ));
                }
            }
            // Check orthogonality R^T R == I.
            for i in 0..k {
                for j in 0..k {
                    let mut dot = 0.0;
                    for a in 0..k {
                        dot += r[a * k + i] * r[a * k + j];
                    }
                    let expected = if i == j { 1.0 } else { 0.0 };
                    if (dot - expected).abs() > orthogonality_tol {
                        return Err(DiagnosticError::new(
                            ErrorDomain::PLUGIN,
                            ErrorCode::INVALID_ARGUMENT,
                            format!(
                                "Rotation block {} is not orthogonal: (R^T R)[{}, {}] = {} (expected {})",
                                b_idx, i, j, dot, expected
                            ),
                        ));
                    }
                }
            }
        }
        Ok(Self { blocks })
    }

    /// Convenience constructor for 2D nodal rotations `(dof_x, dof_y, theta_radians)` where
    /// `u_global = [[cos, -sin], [sin, cos]] u_local`.
    pub fn from_2d_angles(rotations: &[(usize, usize, f64)]) -> KernelResult<Self> {
        let mut blocks = Vec::with_capacity(rotations.len());
        for &(dx, dy, theta) in rotations {
            if !theta.is_finite() {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::NonFiniteValue,
                    "Non-finite rotation angle",
                ));
            }
            let (s, c) = theta.sin_cos();
            blocks.push((vec![dx, dy], vec![c, -s, s, c]));
        }
        Self::try_new(blocks)
    }

    /// Convenience constructor for 3D nodal rotations `([dx, dy, dz], R_3x3_row_major)`.
    pub fn from_3d_frames(rotations: &[([usize; 3], [[f64; 3]; 3])]) -> KernelResult<Self> {
        let mut blocks = Vec::with_capacity(rotations.len());
        for &(dofs, r) in rotations {
            let flat = vec![
                r[0][0], r[0][1], r[0][2], r[1][0], r[1][1], r[1][2], r[2][0], r[2][1], r[2][2],
            ];
            blocks.push((dofs.to_vec(), flat));
        }
        Self::try_new(blocks)
    }

    /// Builds a `LocalFrameRotationPass` directly from `mesh.node_frames` (`CD` frames) and
    /// `layout`, rotating BOTH active translational `(Tx, Ty, Tz)` (or 2D `(Tx, Ty)`) and
    /// active rotational `(Rx, Ry, Rz)` DOF triplets with the node's `Q_cd` column-basis matrix.
    pub fn from_mesh(mesh: &MeshIR, layout: &DofLayout) -> KernelResult<Self> {
        let mut blocks = Vec::new();
        for (&nid, &fid) in &mesh.node_frames {
            let frame = mesh.frames.get(&fid).ok_or_else(|| {
                domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("Missing LocalFrame {:?} for {:?}", fid, nid),
                )
            })?;
            let basis = frame.basis_at(mesh.coord(nid));
            let r3 = vec![
                basis[0][0], basis[1][0], basis[2][0],
                basis[0][1], basis[1][1], basis[2][1],
                basis[0][2], basis[1][2], basis[2][2],
            ];

            let tx = layout.node_dof(nid, DofKind::Tx);
            let ty = layout.node_dof(nid, DofKind::Ty);
            let tz = layout.node_dof(nid, DofKind::Tz);
            match (tx, ty, tz) {
                (Some(dx), Some(dy), Some(dz)) => {
                    blocks.push((vec![dx, dy, dz], r3.clone()));
                }
                (Some(dx), Some(dy), None) => {
                    let r2 = vec![
                        basis[0][0], basis[1][0],
                        basis[0][1], basis[1][1],
                    ];
                    blocks.push((vec![dx, dy], r2));
                }
                _ => {}
            }

            let rx = layout.node_dof(nid, DofKind::Rx);
            let ry = layout.node_dof(nid, DofKind::Ry);
            let rz = layout.node_dof(nid, DofKind::Rz);
            if let (Some(drx), Some(dry), Some(drz)) = (rx, ry, rz) {
                blocks.push((vec![drx, dry, drz], r3));
            }
        }
        Self::try_new(blocks)
    }

    /// Returns `true` when this pass contains no nodal rotation blocks.
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    /// Transforms a full-DOF vector from global Cartesian coordinates into nodal local `CD`
    /// coordinates: `v_local = T^T * v_global`.
    pub fn global_to_local(&self, v_global: &[f64]) -> KernelResult<Vec<f64>> {
        let mut v_local = v_global.to_vec();
        let n = v_local.len();
        for (dofs, r) in &self.blocks {
            let k = dofs.len();
            let mut g_vals = Vec::with_capacity(k);
            for &d in dofs {
                if d >= n {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!("Rotation DOF {} out of bounds for vector len {}", d, n),
                    ));
                }
                g_vals.push(v_global[d]);
            }
            // v_local[j] = sum_i Q[i][j] * v_global[i] = (Q^T * v_global)[j]
            for (j, &d_j) in dofs.iter().enumerate() {
                let mut acc = 0.0;
                for i in 0..k {
                    acc += r[i * k + j] * g_vals[i];
                }
                v_local[d_j] = acc;
            }
        }
        Ok(v_local)
    }

    /// Transforms a full-DOF vector from nodal local `CD` coordinates into global Cartesian
    /// coordinates: `v_global = T * v_local`.
    pub fn local_to_global(&self, v_local: &[f64]) -> KernelResult<Vec<f64>> {
        let mut v_global = v_local.to_vec();
        let n = v_global.len();
        for (dofs, r) in &self.blocks {
            let k = dofs.len();
            let mut l_vals = Vec::with_capacity(k);
            for &d in dofs {
                if d >= n {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!("Rotation DOF {} out of bounds for vector len {}", d, n),
                    ));
                }
                l_vals.push(v_local[d]);
            }
            // v_global[i] = sum_j Q[i][j] * v_local[j] = (Q * v_local)[i]
            for (i, &d_i) in dofs.iter().enumerate() {
                let mut acc = 0.0;
                for j in 0..k {
                    acc += r[i * k + j] * l_vals[j];
                }
                v_global[d_i] = acc;
            }
        }
        Ok(v_global)
    }

    pub fn descriptor(&self) -> PluginDescriptor {
        local_frame_rotation_descriptor()
    }

    /// Applies the identical orthogonal congruence `A_local = T^T A_global T` to any symmetric
    /// or general matrix `A` (such as mass `M` or geometric stiffness `K_g`), preserving `MatrixStorage`.
    pub fn transform_matrix(&self, matrix: &CscMatrix) -> KernelResult<CscMatrix> {
        if matrix.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::UNSUPPORTED_DEVICE,
                format!(
                    "LocalFrameRotationPass::transform_matrix supports CPU only, got {:?}",
                    matrix.device()
                ),
            ));
        }
        let n = matrix.nrows();
        if matrix.ncols() != n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "LocalFrameRotationPass::transform_matrix requires square matrix, got {}x{}",
                    n,
                    matrix.ncols()
                ),
            ));
        }
        if self.blocks.is_empty() {
            return Ok(matrix.clone());
        }

        let mut t_rows: Vec<Vec<(usize, f64)>> = (0..n).map(|i| vec![(i, 1.0)]).collect();
        for (dofs, r) in &self.blocks {
            let k = dofs.len();
            for (local_i, &d_i) in dofs.iter().enumerate() {
                if d_i >= n {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!("Rotation DOF {} out of bounds for dim {}", d_i, n),
                    ));
                }
                let mut row = Vec::with_capacity(k);
                for (local_j, &d_j) in dofs.iter().enumerate() {
                    if d_j >= n {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::InvalidTopology,
                            format!("Rotation DOF {} out of bounds for dim {}", d_j, n),
                        ));
                    }
                    let coeff = r[local_i * k + local_j];
                    if coeff != 0.0 {
                        row.push((d_j, coeff));
                    }
                }
                t_rows[d_i] = row;
            }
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
                    for &(a, ta) in &t_rows[r] {
                        for &(b, tb) in &t_rows[c] {
                            let prod = ta * v * tb;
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
        CscMatrix::from_triplets(n, n, storage, &triplets)
    }
}

impl SystemPass for LocalFrameRotationPass {
    fn id(&self) -> &str {
        PASS_LOCAL_FRAME_ROTATION_ID
    }

    fn forward(&self, sys: ReducedSystem) -> KernelResult<(ReducedSystem, UndoToken)> {
        let n = validate_reduced_system(self.id(), &sys)?;
        if self.blocks.is_empty() {
            let token = UndoToken {
                pass_id: self.id().to_string(),
                before_versions: sys.versions,
                after_versions: sys.versions,
                subcase_id: sys.subcase_id,
                payload: UndoPayload::LocalRotation { blocks: Vec::new() },
            };
            return Ok((sys, token));
        }

        // Build sparse rows of T: u_global[i] = sum_{(local_col, coeff)} coeff * u_local[local_col].
        let mut t_rows: Vec<Vec<(usize, f64)>> = (0..n).map(|i| vec![(i, 1.0)]).collect();
        for (dofs, r) in &self.blocks {
            let k = dofs.len();
            for (local_i, &d_i) in dofs.iter().enumerate() {
                if d_i >= n {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::InvalidTopology,
                        format!("Rotation DOF {} out of bounds for dim {}", d_i, n),
                    ));
                }
                let mut row = Vec::with_capacity(k);
                for (local_j, &d_j) in dofs.iter().enumerate() {
                    if d_j >= n {
                        return Err(domain_error(
                            DOMAIN_VARIATIONAL,
                            DomainErrorCode::InvalidTopology,
                            format!("Rotation DOF {} out of bounds for dim {}", d_j, n),
                        ));
                    }
                    let coeff = r[local_i * k + local_j];
                    if coeff != 0.0 {
                        row.push((d_j, coeff));
                    }
                }
                t_rows[d_i] = row;
            }
        }

        // f_local = T^T f_global
        let mut f_local = vec![0.0_f64; n];
        for i in 0..n {
            let fi = sys.rhs[i];
            if fi != 0.0 {
                for &(j, t_ij) in &t_rows[i] {
                    f_local[j] += t_ij * fi;
                }
            }
        }

        // K_local = T^T K_global T, preserving MatrixStorage.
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
                    for &(a, ta) in &t_rows[r] {
                        for &(b, tb) in &t_rows[c] {
                            let prod = ta * v * tb;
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

        let k_local = CscMatrix::from_triplets(n, n, storage, &triplets)?;
        let before_versions = sys.versions;
        let after_versions = before_versions.bump_pattern().bump_rhs_only();

        let reduced = ReducedSystem {
            versions: after_versions,
            subcase_id: sys.subcase_id,
            matrix: k_local,
            rhs: f_local,
            properties: sys.properties,
            active_dof_count: n,
        };
        let token = UndoToken {
            pass_id: self.id().to_string(),
            before_versions,
            after_versions,
            subcase_id: sys.subcase_id,
            payload: UndoPayload::LocalRotation {
                blocks: self.blocks.clone(),
            },
        };
        Ok((reduced, token))
    }

    fn backward(&self, sol: SystemSolution, token: &UndoToken) -> KernelResult<SystemSolution> {
        validate_backward_token(self.id(), &sol, token)?;
        let blocks = match &token.payload {
            UndoPayload::LocalRotation { blocks } => blocks,
            _ => {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    "UndoToken payload mismatch in LocalFrameRotationPass",
                ));
            }
        };

        let mut u_global = sol.u.clone();
        let n = u_global.len();
        for (dofs, r) in blocks {
            let k = dofs.len();
            let mut local_vals = Vec::with_capacity(k);
            for &d in dofs {
                if d >= n {
                    return Err(domain_error(
                        DOMAIN_VARIATIONAL,
                        DomainErrorCode::UndoTokenMismatch,
                        format!("Rotation DOF {} out of bounds for solution len {}", d, n),
                    ));
                }
                local_vals.push(sol.u[d]);
            }
            // u_global = R * u_local
            for (i, &d_i) in dofs.iter().enumerate() {
                let mut acc = 0.0;
                for j in 0..k {
                    acc += r[i * k + j] * local_vals[j];
                }
                u_global[d_i] = acc;
            }
        }

        Ok(SystemSolution {
            versions: token.before_versions,
            subcase_id: sol.subcase_id,
            u: u_global,
            lambda_support: sol.lambda_support,
            lambda_mpc: sol.lambda_mpc,
        })
    }
}

// ============================================================================
// 3. AutoSpcPass (`pass.auto_spc`)
// ============================================================================

/// Diagnostic report recorded by `AutoSpcPass::forward`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutoSpcReport {
    /// `(dof_index, original_diagonal_value)` constrained automatically to `0.0`.
    pub constrained_dofs: Vec<(usize, f64)>,
    pub diag_tol: f64,
}

/// Automatically detects and constrains zero/near-zero diagonal DOFs (`|K_ii| <= diag_tol`)
/// and (when nodal 2×2/3×3 translational/rotational blocks are supplied) rank-deficient
/// nodal stiffness blocks (NASTRAN GPST `|λ_k| <= ratio_tol * λ_max`) to `0.0` via elimination,
/// emitting structured metadata/events and restoring `0.0` in `backward`.
pub struct AutoSpcPass {
    diag_tol: f64,
    nodal_blocks: Vec<Vec<usize>>,
    block_ratio_tol: f64,
    event_sink: Option<Arc<dyn EventSink>>,
    last_report: Mutex<Option<AutoSpcReport>>,
}

impl AutoSpcPass {
    pub fn try_new(diag_tol: f64) -> KernelResult<Self> {
        if !diag_tol.is_finite() || diag_tol < 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("AutoSpcPass diag_tol must be finite and non-negative, got {}", diag_tol),
            ));
        }
        Ok(Self {
            diag_tol,
            nodal_blocks: Vec::new(),
            block_ratio_tol: 1e-8,
            event_sink: None,
            last_report: Mutex::new(None),
        })
    }

    /// Attaches nodal 2×2/3×3 translational and rotational DOF blocks (in reduced-system indexing)
    /// for NASTRAN GPST-style grid-point singularity detection (`|λ_k| <= ratio_tol * λ_max`).
    pub fn with_nodal_blocks(mut self, blocks: Vec<Vec<usize>>, ratio_tol: f64) -> Self {
        self.nodal_blocks = blocks;
        if ratio_tol.is_finite() && ratio_tol >= 0.0 {
            self.block_ratio_tol = ratio_tol;
        }
        self
    }

    pub fn with_event_sink(mut self, sink: Arc<dyn EventSink>) -> Self {
        self.event_sink = Some(sink);
        self
    }

    pub fn last_report(&self) -> Option<AutoSpcReport> {
        self.last_report.lock().ok().and_then(|g| g.clone())
    }

    pub fn descriptor(&self) -> PluginDescriptor {
        auto_spc_descriptor()
    }

    /// Restricts a secondary matrix `A` (such as mass `M` or geometric stiffness `K_g`)
    /// to the exact surviving DOFs recorded in `token` (`A_kept = Z^T A Z`).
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
                    "UndoToken payload mismatch in AutoSpcPass::transform_matrix",
                ));
            }
        };
        if matrix.nrows() != full_dim || matrix.ncols() != full_dim {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "AutoSpcPass::transform_matrix dimension mismatch: matrix {}x{}, expected {}x{}",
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

    /// Restricts a vector `v` to the surviving DOFs recorded in `token` (`v_kept = Z^T v`).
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
                    "UndoToken payload mismatch in AutoSpcPass::transform_vector",
                ));
            }
        };
        if v.len() != full_dim {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "AutoSpcPass::transform_vector length mismatch: {}, expected {}",
                    v.len(),
                    full_dim
                ),
            ));
        }
        Ok(free_to_full.iter().map(|&idx| v[idx]).collect())
    }
}

impl Default for AutoSpcPass {
    fn default() -> Self {
        Self::try_new(1e-12).expect("default diag_tol is valid")
    }
}

impl SystemPass for AutoSpcPass {
    fn id(&self) -> &str {
        PASS_AUTO_SPC_ID
    }

    fn forward(&self, sys: ReducedSystem) -> KernelResult<(ReducedSystem, UndoToken)> {
        let n = validate_reduced_system(self.id(), &sys)?;
        if sys.properties.is_saddle_point
            || sys.properties.expected_definiteness == ExpectedDefiniteness::Indefinite
        {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "{} cannot operate on augmented saddle-point or indefinite systems \
                     (is_saddle_point={}, expected_definiteness={:?}): eliminating zero-diagonal \
                     rows would silently delete Lagrange multiplier constraint equations",
                    self.id(),
                    sys.properties.is_saddle_point,
                    sys.properties.expected_definiteness
                ),
            )
            .with_context_str("pass_id", self.id())
            .with_context_bool("is_saddle_point", sys.properties.is_saddle_point)
            .with_context_str(
                "expected_definiteness",
                format!("{:?}", sys.properties.expected_definiteness),
            )
            .with_suggestion(Suggestion::new(
                "disable_auto_spc",
                "Disable AutoSPC (enable_auto_spc = false) when solving Lagrange multiplier saddle-point systems",
            ))
            .with_suggestion(Suggestion::new(
                "use_constraint_method",
                "Switch constraint_method to Elimination if AutoSPC is required",
            )));
        }
        let diag = extract_diagonal(&sys.matrix);

        let mut is_fixed = vec![false; n];
        for (dof, &d_val) in diag.iter().enumerate() {
            if d_val.abs() <= self.diag_tol {
                is_fixed[dof] = true;
            }
        }

        // Optional NASTRAN GPST 2×2 / 3×3 nodal block singularity test (only on PSD blocks):
        // Because K is symmetric PSD, any zero eigenvalue of a nodal principal submatrix K_bb
        // mathematically guarantees a global nullspace vector of K (zero false positives!).
        if !self.nodal_blocks.is_empty() && self.block_ratio_tol > 0.0 {
            for block in &self.nodal_blocks {
                let active: Vec<usize> = block
                    .iter()
                    .copied()
                    .filter(|&d| d < n && !is_fixed[d])
                    .collect();
                let m = active.len();
                if m < 2 || m > 3 {
                    continue;
                }
                let mut sub = [[0.0_f64; 3]; 3];
                for a in 0..m {
                    let da = active[a];
                    for b in a..m {
                        let db = active[b];
                        let val = lookup_symmetric_entry(&sys.matrix, da, db);
                        sub[a][b] = val;
                        sub[b][a] = val;
                    }
                }
                let (eigs, vecs) = symmetric_eigen_small(&sub, m);
                let lmax = eigs[..m].iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if lmax <= self.diag_tol {
                    for &d in &active {
                        is_fixed[d] = true;
                    }
                    continue;
                }
                let thresh = self.block_ratio_tol * lmax;
                let mut local_fixed = [false; 3];
                for mode_idx in 0..m {
                    if eigs[mode_idx].abs() <= thresh {
                        // Pick the unfixed DOF in this nodal block with largest |v[a]|
                        // (tie-breaking toward highest component index, matching NASTRAN/MYSTRAN).
                        let mut best_a = None;
                        let mut best_mag = -1.0_f64;
                        for a in 0..m {
                            if local_fixed[a] {
                                continue;
                            }
                            let mag = vecs[a][mode_idx].abs();
                            if mag >= best_mag - 1e-12 {
                                best_mag = mag;
                                best_a = Some(a);
                            }
                        }
                        if let Some(a) = best_a {
                            local_fixed[a] = true;
                            is_fixed[active[a]] = true;
                        }
                    }
                }
            }
        }

        let mut constrained_dofs = Vec::new();
        for dof in 0..n {
            if is_fixed[dof] {
                constrained_dofs.push((dof, diag[dof]));
            }
        }

        let report = AutoSpcReport {
            constrained_dofs: constrained_dofs.clone(),
            diag_tol: self.diag_tol,
        };
        if let Ok(mut guard) = self.last_report.lock() {
            *guard = Some(report.clone());
        }
        if !constrained_dofs.is_empty() {
            if let Some(sink) = &self.event_sink {
                sink.emit(Event {
                    seq: 0,
                    timestamp_ms: 0,
                    source: self.id().to_string(),
                    kind: EventKind::Custom {
                        kind: "auto_spc_applied".to_string(),
                        payload: serde_json::to_value(&report).unwrap_or(serde_json::Value::Null),
                    },
                });
            }
        }

        if constrained_dofs.is_empty() {
            let token = UndoToken {
                pass_id: self.id().to_string(),
                before_versions: sys.versions,
                after_versions: sys.versions,
                subcase_id: sys.subcase_id,
                payload: UndoPayload::DofElimination {
                    full_dim: n,
                    free_to_full: (0..n).collect(),
                    prescribed: Vec::new(),
                },
            };
            return Ok((sys, token));
        }

        let mut full_to_free = vec![None; n];
        let mut free_to_full = Vec::with_capacity(n - constrained_dofs.len());
        for dof in 0..n {
            if !is_fixed[dof] {
                full_to_free[dof] = Some(free_to_full.len());
                free_to_full.push(dof);
            }
        }
        let n_free = free_to_full.len();

        let storage = sys.matrix.storage();
        let mut new_col_ptrs = Vec::with_capacity(n_free + 1);
        new_col_ptrs.push(0usize);
        let mut new_row_indices = Vec::new();
        let mut new_values = Vec::new();
        for j in 0..n {
            if full_to_free[j].is_some() {
                for idx in sys.matrix.col_ptrs()[j]..sys.matrix.col_ptrs()[j + 1] {
                    let r = sys.matrix.row_indices()[idx];
                    if let Some(fr) = full_to_free[r] {
                        new_row_indices.push(fr);
                        new_values.push(sys.matrix.values()[idx]);
                    }
                }
                new_col_ptrs.push(new_row_indices.len());
            }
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
        let rhs_f: Vec<f64> = free_to_full.iter().map(|&d| sys.rhs[d]).collect();

        let before_versions = sys.versions;
        let after_versions = before_versions.bump_dof_layout().bump_rhs_only();
        let mut properties = sys.properties;
        properties.dim = Some((n_free, n_free));

        let prescribed: Vec<(usize, f64)> = constrained_dofs.iter().map(|&(d, _)| (d, 0.0)).collect();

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
                full_dim: n,
                free_to_full,
                prescribed,
            },
        };
        Ok((reduced, token))
    }

    fn backward(&self, sol: SystemSolution, token: &UndoToken) -> KernelResult<SystemSolution> {
        validate_backward_token(self.id(), &sol, token)?;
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
                    "UndoToken payload mismatch in AutoSpcPass",
                ));
            }
        };
        if sol.u.len() != free_to_full.len() || free_to_full.len() + prescribed.len() != full_dim {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                "Dimension mismatch in AutoSpcPass::backward",
            ));
        }

        let mut u_full = vec![0.0; full_dim];
        for (&val, &full_idx) in sol.u.iter().zip(free_to_full.iter()) {
            u_full[full_idx] = val;
        }
        for &(full_idx, g) in prescribed {
            u_full[full_idx] = g;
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

// ============================================================================
// 4. PenaltyConstraintPass (`constraint.penalty`)
// ============================================================================

/// Condition-number / ill-conditioning diagnostic recorded by `PenaltyConstraintPass::forward`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PenaltyConditionReport {
    pub alpha: f64,
    pub estimated_condition: f64,
    pub threshold: f64,
    pub warning_emitted: bool,
    pub warning: Option<DiagnosticError>,
}

#[derive(Clone)]
struct PenaltyUndo {
    dim: usize,
    alpha: f64,
    support: Option<(CscMatrix, Vec<f64>)>,
    mpc: Option<(CscMatrix, Vec<f64>)>,
}

/// Penalty method constraint pass (`K + alpha C^T C`, `f + alpha C^T g`) covering both
/// support (`C_s`) and internal MPC (`C_m`) constraints.
///
/// Recovers `lambda = alpha * (C u - g)` in `backward` per §4.3 and emits a structured
/// ill-conditioning warning whenever the estimated condition indicator (exact `1 + alpha`
/// for `K = I_2, C = [1, 0]`) exceeds `cond_warn_threshold` per §7.2.
pub struct PenaltyConstraintPass {
    alpha: f64,
    cond_warn_threshold: f64,
    support: Option<(CscMatrix, Vec<f64>)>,
    mpc: Option<(CscMatrix, Vec<f64>)>,
    event_sink: Option<Arc<dyn EventSink>>,
    last_report: Mutex<Option<PenaltyConditionReport>>,
}

impl PenaltyConstraintPass {
    pub fn try_new(
        alpha: f64,
        support: Option<(CscMatrix, Vec<f64>)>,
        mpc: Option<(CscMatrix, Vec<f64>)>,
    ) -> KernelResult<Self> {
        Self::with_threshold(alpha, 1e8, support, mpc)
    }

    pub fn with_threshold(
        alpha: f64,
        cond_warn_threshold: f64,
        support: Option<(CscMatrix, Vec<f64>)>,
        mpc: Option<(CscMatrix, Vec<f64>)>,
    ) -> KernelResult<Self> {
        if !alpha.is_finite() || alpha <= 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!("Penalty parameter alpha must be finite and > 0, got {}", alpha),
            ));
        }
        if !cond_warn_threshold.is_finite() || cond_warn_threshold < 1.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "Penalty cond_warn_threshold must be finite and >= 1.0, got {}",
                    cond_warn_threshold
                ),
            ));
        }
        for block in [&support, &mpc].into_iter().flatten() {
            let (c, g) = block;
            if c.device() != DeviceKind::Cpu {
                return Err(DiagnosticError::new(
                    ErrorDomain::DATA_PLANE,
                    ErrorCode::UNSUPPORTED_DEVICE,
                    format!("Penalty constraint matrix supports CPU only, got {:?}", c.device()),
                ));
            }
            if c.storage() != MatrixStorage::General {
                return Err(DiagnosticError::new(
                    ErrorDomain::DATA_PLANE,
                    ErrorCode::INVALID_SPARSE_MATRIX,
                    format!("Constraint matrix C must use General storage, got {:?}", c.storage()),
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
                    "Non-finite entry in penalty constraint matrix C or RHS g",
                ));
            }
        }
        Ok(Self {
            alpha,
            cond_warn_threshold,
            support,
            mpc,
            event_sink: None,
            last_report: Mutex::new(None),
        })
    }

    pub fn from_constraint_set(
        alpha: f64,
        cond_warn_threshold: f64,
        cset: &ConstraintSet,
        layout: &DofLayout,
    ) -> KernelResult<Self> {
        let (support, mpc) = build_constraint_blocks_from_set(cset, layout)?;
        Self::with_threshold(alpha, cond_warn_threshold, support, mpc)
    }

    pub fn with_event_sink(mut self, sink: Arc<dyn EventSink>) -> Self {
        self.event_sink = Some(sink);
        self
    }

    pub fn alpha(&self) -> f64 {
        self.alpha
    }

    pub fn last_report(&self) -> Option<PenaltyConditionReport> {
        self.last_report.lock().ok().and_then(|g| g.clone())
    }

    pub fn descriptor(&self) -> PluginDescriptor {
        penalty_constraint_descriptor()
    }
}

impl SystemPass for PenaltyConstraintPass {
    fn id(&self) -> &str {
        CONSTRAINT_PENALTY_ID
    }

    fn forward(&self, sys: ReducedSystem) -> KernelResult<(ReducedSystem, UndoToken)> {
        let n = validate_reduced_system(self.id(), &sys)?;
        let storage = sys.matrix.storage();

        let mut triplets: Vec<(usize, usize, f64)> = Vec::with_capacity(sys.matrix.nnz() * 2);
        for col in 0..n {
            for idx in sys.matrix.col_ptrs()[col]..sys.matrix.col_ptrs()[col + 1] {
                triplets.push((sys.matrix.row_indices()[idx], col, sys.matrix.values()[idx]));
            }
        }
        let mut rhs_pen = sys.rhs.clone();

        let mut add_block = |c: &CscMatrix, g: &[f64]| -> KernelResult<()> {
            if c.ncols() != n {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("Penalty constraint C.ncols() {} != system dim {}", c.ncols(), n),
                ));
            }
            // Group entries by constraint row so C^T C = sum_r c_r c_r^T.
            let mut rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); c.nrows()];
            for col in 0..c.ncols() {
                for idx in c.col_ptrs()[col]..c.col_ptrs()[col + 1] {
                    let r = c.row_indices()[idx];
                    let v = c.values()[idx];
                    if v != 0.0 {
                        rows[r].push((col, v));
                    }
                }
            }
            for (r, entries) in rows.iter().enumerate() {
                let gr = g[r];
                for &(a, ca) in entries {
                    rhs_pen[a] += self.alpha * ca * gr;
                    for &(b, cb) in entries {
                        let contrib = self.alpha * ca * cb;
                        match storage {
                            MatrixStorage::General => triplets.push((a, b, contrib)),
                            MatrixStorage::SymmetricLower => {
                                if a >= b {
                                    triplets.push((a, b, contrib));
                                }
                            }
                            MatrixStorage::SymmetricUpper => {
                                if a <= b {
                                    triplets.push((a, b, contrib));
                                }
                            }
                        }
                    }
                }
            }
            Ok(())
        };

        if let Some((cs, gs)) = &self.support {
            add_block(cs, gs)?;
        }
        if let Some((cm, gm)) = &self.mpc {
            add_block(cm, gm)?;
        }

        if rhs_pen.iter().any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite RHS produced by PenaltyConstraintPass",
            ));
        }

        let k_pen = CscMatrix::from_triplets(n, n, storage, &triplets)?;

        // Condition indicator: diagonal ratio max(|diag|) / min(|diag|) over non-zero diagonals.
        // For K = I_2, C = [1, 0], diag(K_pen) = [1 + alpha, 1] => exact ratio `1 + alpha` (§7.2).
        let diag = extract_diagonal(&k_pen);
        let mut max_d = 0.0_f64;
        let mut min_pos_d = f64::INFINITY;
        for &d in &diag {
            let a = d.abs();
            if a > max_d {
                max_d = a;
            }
            if a > 0.0 && a < min_pos_d {
                min_pos_d = a;
            }
        }
        let estimated_condition = if min_pos_d.is_finite() && min_pos_d > 0.0 {
            max_d / min_pos_d
        } else {
            f64::INFINITY
        };

        let warning_emitted = estimated_condition > self.cond_warn_threshold;
        let warning = if warning_emitted {
            Some(
                DiagnosticError::new(
                    ErrorDomain::PLUGIN,
                    ErrorCode::NUMERICAL_FAILURE,
                    format!(
                        "Penalty stiffness matrix ill-conditioning warning: estimated condition {} exceeds threshold {} (alpha = {})",
                        estimated_condition, self.cond_warn_threshold, self.alpha
                    ),
                )
                .with_context_f64("alpha", self.alpha)
                .with_context_f64("estimated_condition", estimated_condition)
                .with_context_f64("threshold", self.cond_warn_threshold),
            )
        } else {
            None
        };

        let report = PenaltyConditionReport {
            alpha: self.alpha,
            estimated_condition,
            threshold: self.cond_warn_threshold,
            warning_emitted,
            warning,
        };
        if let Ok(mut guard) = self.last_report.lock() {
            *guard = Some(report.clone());
        }
        if warning_emitted {
            if let Some(sink) = &self.event_sink {
                sink.emit(Event {
                    seq: 0,
                    timestamp_ms: 0,
                    source: self.id().to_string(),
                    kind: EventKind::Custom {
                        kind: "penalty_ill_conditioning_warning".to_string(),
                        payload: serde_json::json!({
                            "alpha": self.alpha,
                            "estimated_condition": estimated_condition,
                            "threshold": self.cond_warn_threshold,
                        }),
                    },
                });
            }
        }

        let before_versions = sys.versions;
        let has_constraints = self.support.is_some() || self.mpc.is_some();
        let after_versions = if has_constraints {
            before_versions.bump_pattern().bump_rhs_only()
        } else {
            before_versions
        };

        let reduced = ReducedSystem {
            versions: after_versions,
            subcase_id: sys.subcase_id,
            matrix: k_pen,
            rhs: rhs_pen,
            properties: sys.properties,
            active_dof_count: n,
        };
        let token = UndoToken {
            pass_id: self.id().to_string(),
            before_versions,
            after_versions,
            subcase_id: sys.subcase_id,
            payload: UndoPayload::Custom(Arc::new(PenaltyUndo {
                dim: n,
                alpha: self.alpha,
                support: self.support.clone(),
                mpc: self.mpc.clone(),
            })),
        };
        Ok((reduced, token))
    }

    fn backward(&self, sol: SystemSolution, token: &UndoToken) -> KernelResult<SystemSolution> {
        validate_backward_token(self.id(), &sol, token)?;
        let undo = match &token.payload {
            UndoPayload::Custom(any) => any.downcast_ref::<PenaltyUndo>().ok_or_else(|| {
                domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    "UndoToken payload mismatch in PenaltyConstraintPass",
                )
            })?,
            _ => {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    "UndoToken payload mismatch in PenaltyConstraintPass",
                ));
            }
        };
        if sol.u.len() != undo.dim {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                format!(
                    "PenaltyConstraintPass solution length {} != expected {}",
                    sol.u.len(),
                    undo.dim
                ),
            ));
        }

        let lambda_support = match &undo.support {
            Some((cs, gs)) => Some(compute_penalty_multipliers(cs, &sol.u, gs, undo.alpha)?),
            None => sol.lambda_support,
        };
        let lambda_mpc = match &undo.mpc {
            Some((cm, gm)) => Some(compute_penalty_multipliers(cm, &sol.u, gm, undo.alpha)?),
            None => sol.lambda_mpc,
        };

        Ok(SystemSolution {
            versions: token.before_versions,
            subcase_id: sol.subcase_id,
            u: sol.u,
            lambda_support,
            lambda_mpc,
        })
    }
}

// ============================================================================
// 5. LagrangeConstraintPass (`constraint.lagrange`)
// ============================================================================

/// Exact Lagrange multiplier saddle-point constraint pass (`[K C^T; C 0] [u; lambda] = [f; g]`).
///
/// Follows the §4.3 equilibrium sign convention `f_int - f_ext + C^T lambda = 0`.
/// Rejects zero, duplicate, or linearly dependent constraint rows with
/// `DomainErrorCode::SingularConstraint` and stamps `ExpectedDefiniteness::Indefinite`,
/// `NeedsPivoting::Partial`, and `is_saddle_point = true` on `ReducedSystem.properties` (§3.1).
#[derive(Debug, Clone)]
pub struct LagrangeConstraintPass {
    support: Option<(CscMatrix, Vec<f64>)>,
    mpc: Option<(CscMatrix, Vec<f64>)>,
    dependence_tol: f64,
}

impl LagrangeConstraintPass {
    pub fn try_new(
        support: Option<(CscMatrix, Vec<f64>)>,
        mpc: Option<(CscMatrix, Vec<f64>)>,
    ) -> KernelResult<Self> {
        Self::with_dependence_tol(support, mpc, 1e-10)
    }

    pub fn with_dependence_tol(
        support: Option<(CscMatrix, Vec<f64>)>,
        mpc: Option<(CscMatrix, Vec<f64>)>,
        dependence_tol: f64,
    ) -> KernelResult<Self> {
        if !dependence_tol.is_finite() || dependence_tol < 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "LagrangeConstraintPass dependence_tol must be finite and non-negative",
            ));
        }
        for block in [&support, &mpc].into_iter().flatten() {
            let (c, g) = block;
            if c.device() != DeviceKind::Cpu {
                return Err(DiagnosticError::new(
                    ErrorDomain::DATA_PLANE,
                    ErrorCode::UNSUPPORTED_DEVICE,
                    format!("Lagrange constraint matrix supports CPU only, got {:?}", c.device()),
                ));
            }
            if c.storage() != MatrixStorage::General {
                return Err(DiagnosticError::new(
                    ErrorDomain::DATA_PLANE,
                    ErrorCode::INVALID_SPARSE_MATRIX,
                    format!("Constraint matrix C must use General storage, got {:?}", c.storage()),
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
                    "Non-finite entry in Lagrange constraint matrix C or RHS g",
                ));
            }
        }
        Ok(Self {
            support,
            mpc,
            dependence_tol,
        })
    }

    pub fn from_constraint_set(cset: &ConstraintSet, layout: &DofLayout) -> KernelResult<Self> {
        let (support, mpc) = build_constraint_blocks_from_set(cset, layout)?;
        Self::try_new(support, mpc)
    }

    /// Builds an augmented heterogeneous `DofLayout` adding `DofOwner::Constraint(cid)` multiplier
    /// DOFs alongside existing primal DOFs (§4.2).
    pub fn augment_dof_layout(
        base: &DofLayout,
        constraint_ids: &[ConstraintId],
    ) -> DofLayout {
        let mut builder = DofLayoutBuilder::new();
        for key in base.keys() {
            builder.activate(key.owner, key.kind);
        }
        for &cid in constraint_ids {
            builder.activate(DofOwner::Constraint(cid), DofKind::LagrangeMultiplier);
        }
        builder.build_serial()
    }

    pub fn descriptor(&self) -> PluginDescriptor {
        lagrange_constraint_descriptor()
    }
}

/// Verifies full row rank of the combined constraint matrix `C = [C_s; C_m]` using
/// fast disjoint-column short-circuit + 2-pass Modified Gram-Schmidt on overlapping rows.
fn validate_constraint_row_independence(
    n: usize,
    rows: &[Vec<(usize, f64)>],
    dep_tol: f64,
) -> KernelResult<()> {
    let m = rows.len();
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

    // Track how many rows touch each column to fast-path strictly disjoint rows.
    let mut col_degree = vec![0usize; n];
    for (r_idx, row) in rows.iter().enumerate() {
        let norm_sq: f64 = row.iter().map(|&(_, v)| v * v).sum();
        if norm_sq.sqrt() <= dep_tol {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::SingularConstraint,
                format!("Zero or near-zero constraint row {}", r_idx),
            )
            .with_context_usize("row", r_idx));
        }
        for &(col, val) in row {
            if val != 0.0 {
                col_degree[col] += 1;
            }
        }
    }

    // Only rows that share at least one column with another row can be linearly dependent.
    let mut basis: Vec<Vec<(usize, f64)>> = Vec::new();
    for (r_idx, row) in rows.iter().enumerate() {
        let is_disjoint = row.iter().all(|&(c, v)| v == 0.0 || col_degree[c] <= 1);
        if is_disjoint {
            continue;
        }

        let orig_norm = row.iter().map(|&(_, v)| v * v).sum::<f64>().sqrt();
        let mut dense = vec![0.0_f64; n];
        for &(c, v) in row {
            dense[c] += v;
        }

        // Two-pass Modified Gram-Schmidt for numerical orthogonality stability.
        for _ in 0..2 {
            for q in &basis {
                let mut dot = 0.0;
                for &(c, qv) in q {
                    dot += dense[c] * qv;
                }
                if dot != 0.0 {
                    for &(c, qv) in q {
                        dense[c] -= dot * qv;
                    }
                }
            }
        }

        let rem_norm = dense.iter().map(|v| v * v).sum::<f64>().sqrt();
        if rem_norm <= dep_tol * orig_norm {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::SingularConstraint,
                format!(
                    "Duplicate or linearly dependent constraint row {} detected (orthogonal residual {} <= {} * {})",
                    r_idx, rem_norm, dep_tol, orig_norm
                ),
            )
            .with_context_usize("row", r_idx)
            .with_context_f64("residual_norm", rem_norm));
        }

        let inv = 1.0 / rem_norm;
        let sparse_q: Vec<(usize, f64)> = dense
            .iter()
            .enumerate()
            .filter_map(|(c, &v)| {
                let nv = v * inv;
                if nv.abs() > 1e-15 {
                    Some((c, nv))
                } else {
                    None
                }
            })
            .collect();
        basis.push(sparse_q);
    }

    Ok(())
}

impl SystemPass for LagrangeConstraintPass {
    fn id(&self) -> &str {
        CONSTRAINT_LAGRANGE_ID
    }

    fn forward(&self, sys: ReducedSystem) -> KernelResult<(ReducedSystem, UndoToken)> {
        let n = validate_reduced_system(self.id(), &sys)?;
        let m_s = self.support.as_ref().map(|(_, g)| g.len()).unwrap_or(0);
        let m_m = self.mpc.as_ref().map(|(_, g)| g.len()).unwrap_or(0);
        let m = m_s + m_m;

        if m == 0 {
            let token = UndoToken {
                pass_id: self.id().to_string(),
                before_versions: sys.versions,
                after_versions: sys.versions,
                subcase_id: sys.subcase_id,
                payload: UndoPayload::LagrangeAugmentation {
                    primal_dim: n,
                    support_range: None,
                    mpc_range: None,
                },
            };
            return Ok((sys, token));
        }

        let mut c_rows: Vec<Vec<(usize, f64)>> = vec![Vec::new(); m];
        let mut g_all = Vec::with_capacity(m);

        let mut load_block = |c: &CscMatrix, g: &[f64], row_offset: usize| -> KernelResult<()> {
            if c.ncols() != n {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!("Lagrange constraint C.ncols() {} != system dim {}", c.ncols(), n),
                ));
            }
            for col in 0..c.ncols() {
                for idx in c.col_ptrs()[col]..c.col_ptrs()[col + 1] {
                    let r = row_offset + c.row_indices()[idx];
                    let v = c.values()[idx];
                    if v != 0.0 {
                        c_rows[r].push((col, v));
                    }
                }
            }
            g_all.extend_from_slice(g);
            Ok(())
        };

        if let Some((cs, gs)) = &self.support {
            load_block(cs, gs, 0)?;
        }
        if let Some((cm, gm)) = &self.mpc {
            load_block(cm, gm, m_s)?;
        }

        validate_constraint_row_independence(n, &c_rows, self.dependence_tol)?;

        let total_dim = n + m;
        let storage = sys.matrix.storage();
        let mut triplets = Vec::with_capacity(sys.matrix.nnz() + m * 4);
        for col in 0..n {
            for idx in sys.matrix.col_ptrs()[col]..sys.matrix.col_ptrs()[col + 1] {
                triplets.push((sys.matrix.row_indices()[idx], col, sys.matrix.values()[idx]));
            }
        }

        // Augment saddle-point blocks:
        // [ K    C^T ]
        // [ C     0  ]
        for (r, entries) in c_rows.iter().enumerate() {
            let aug_r = n + r;
            for &(col, val) in entries {
                match storage {
                    MatrixStorage::General => {
                        triplets.push((aug_r, col, val));
                        triplets.push((col, aug_r, val));
                    }
                    MatrixStorage::SymmetricLower => {
                        // aug_r >= n > col -> strictly lower triangle.
                        triplets.push((aug_r, col, val));
                    }
                    MatrixStorage::SymmetricUpper => {
                        // col < n <= aug_r -> strictly upper triangle.
                        triplets.push((col, aug_r, val));
                    }
                }
            }
        }

        let k_aug = CscMatrix::from_triplets(total_dim, total_dim, storage, &triplets)?;
        let mut rhs_aug = Vec::with_capacity(total_dim);
        rhs_aug.extend_from_slice(&sys.rhs);
        rhs_aug.extend_from_slice(&g_all);

        let before_versions = sys.versions;
        let after_versions = before_versions.bump_dof_layout().bump_rhs_only();

        let mut properties = sys.properties;
        properties.expected_definiteness = ExpectedDefiniteness::Indefinite;
        properties.needs_pivoting = NeedsPivoting::Partial;
        properties.is_saddle_point = true;
        properties.dim = Some((total_dim, total_dim));
        properties.storage = storage;

        let support_range = if m_s > 0 { Some((n, n + m_s)) } else { None };
        let mpc_range = if m_m > 0 {
            Some((n + m_s, n + m))
        } else {
            None
        };

        let reduced = ReducedSystem {
            versions: after_versions,
            subcase_id: sys.subcase_id,
            matrix: k_aug,
            rhs: rhs_aug,
            properties,
            active_dof_count: total_dim,
        };
        let token = UndoToken {
            pass_id: self.id().to_string(),
            before_versions,
            after_versions,
            subcase_id: sys.subcase_id,
            payload: UndoPayload::LagrangeAugmentation {
                primal_dim: n,
                support_range,
                mpc_range,
            },
        };
        Ok((reduced, token))
    }

    fn backward(&self, sol: SystemSolution, token: &UndoToken) -> KernelResult<SystemSolution> {
        validate_backward_token(self.id(), &sol, token)?;
        let (primal_dim, support_range, mpc_range) = match &token.payload {
            UndoPayload::LagrangeAugmentation {
                primal_dim,
                support_range,
                mpc_range,
            } => (*primal_dim, *support_range, *mpc_range),
            _ => {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    "UndoToken payload mismatch in LagrangeConstraintPass",
                ));
            }
        };

        let expected_end = mpc_range
            .map(|(_, e)| e)
            .or_else(|| support_range.map(|(_, e)| e))
            .unwrap_or(primal_dim);
        if sol.u.len() != expected_end {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                format!(
                    "Lagrange augmented solution length {} != expected {}",
                    sol.u.len(),
                    expected_end
                ),
            ));
        }

        let u = sol.u[..primal_dim].to_vec();
        let lambda_support = support_range.map(|(a, b)| sol.u[a..b].to_vec());
        let lambda_mpc = mpc_range.map(|(a, b)| sol.u[a..b].to_vec());

        Ok(SystemSolution {
            versions: token.before_versions,
            subcase_id: sol.subcase_id,
            u,
            lambda_support,
            lambda_mpc,
        })
    }
}

// ============================================================================
// 6. EquilibrationScalingPass (`pass.equilibration_scaling`)
// ============================================================================

/// Symmetric diagonal equilibration scaling pass (`D K D y = D f`, `u = D y`),
/// where `D_i = 1 / sqrt(|K_ii|)` for `|K_ii| > min_diag` (and `1.0` otherwise).
///
/// Preserves sparsity pattern, `MatrixStorage`, symmetry, and SPD structure.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EquilibrationScalingPass {
    min_diag: f64,
}

impl Default for EquilibrationScalingPass {
    fn default() -> Self {
        Self { min_diag: 1e-30 }
    }
}

impl EquilibrationScalingPass {
    pub fn try_new(min_diag: f64) -> KernelResult<Self> {
        if !min_diag.is_finite() || min_diag < 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "EquilibrationScalingPass min_diag must be finite and non-negative",
            ));
        }
        Ok(Self { min_diag })
    }

    pub fn descriptor(&self) -> PluginDescriptor {
        equilibration_scaling_descriptor()
    }
}

impl SystemPass for EquilibrationScalingPass {
    fn id(&self) -> &str {
        PASS_EQUILIBRATION_SCALING_ID
    }

    fn forward(&self, sys: ReducedSystem) -> KernelResult<(ReducedSystem, UndoToken)> {
        let n = validate_reduced_system(self.id(), &sys)?;
        let diag = extract_diagonal(&sys.matrix);
        let scale: Vec<f64> = diag
            .iter()
            .map(|&d| {
                let a = d.abs();
                if a > self.min_diag {
                    1.0 / a.sqrt()
                } else {
                    1.0
                }
            })
            .collect();

        // Preserve exact sparsity pattern with `with_updated_values`!
        let mut new_vals = Vec::with_capacity(sys.matrix.nnz());
        for col in 0..n {
            let dc = scale[col];
            for idx in sys.matrix.col_ptrs()[col]..sys.matrix.col_ptrs()[col + 1] {
                let row = sys.matrix.row_indices()[idx];
                new_vals.push(scale[row] * sys.matrix.values()[idx] * dc);
            }
        }
        let k_scaled = sys.matrix.with_updated_values(new_vals)?;
        let rhs_scaled: Vec<f64> = sys
            .rhs
            .iter()
            .zip(scale.iter())
            .map(|(&b, &d)| d * b)
            .collect();

        let before_versions = sys.versions;
        // Pattern is strictly unchanged; only numeric values and RHS change (§3.3).
        let after_versions = before_versions.bump_numeric().bump_rhs_only();

        let reduced = ReducedSystem {
            versions: after_versions,
            subcase_id: sys.subcase_id,
            matrix: k_scaled,
            rhs: rhs_scaled,
            properties: sys.properties,
            active_dof_count: n,
        };
        let token = UndoToken {
            pass_id: self.id().to_string(),
            before_versions,
            after_versions,
            subcase_id: sys.subcase_id,
            payload: UndoPayload::Scaling {
                row_scale: scale.clone(),
                col_scale: scale,
            },
        };
        Ok((reduced, token))
    }

    fn backward(&self, sol: SystemSolution, token: &UndoToken) -> KernelResult<SystemSolution> {
        validate_backward_token(self.id(), &sol, token)?;
        let col_scale = match &token.payload {
            UndoPayload::Scaling { col_scale, .. } => col_scale,
            _ => {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    "UndoToken payload mismatch in EquilibrationScalingPass",
                ));
            }
        };
        if sol.u.len() != col_scale.len() {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                format!(
                    "EquilibrationScalingPass solution length {} != scale length {}",
                    sol.u.len(),
                    col_scale.len()
                ),
            ));
        }

        let u: Vec<f64> = sol
            .u
            .iter()
            .zip(col_scale.iter())
            .map(|(&y, &d)| d * y)
            .collect();
        Ok(SystemSolution {
            versions: token.before_versions,
            subcase_id: sol.subcase_id,
            u,
            lambda_support: sol.lambda_support,
            lambda_mpc: sol.lambda_mpc,
        })
    }
}

// ============================================================================
// 7. ReorderingPass (`pass.reordering` — Reverse Cuthill-McKee)
// ============================================================================

/// Deterministic Reverse Cuthill-McKee (RCM) bandwidth-reducing symmetric permutation pass:
/// `P K P^T y = P f`, `u = P^T y`.
///
/// Preserves symmetry, SPD structure, and `MatrixStorage`.
#[derive(Debug, Default, Clone, Copy)]
pub struct ReorderingPass;

impl ReorderingPass {
    pub fn new() -> Self {
        Self
    }

    pub fn descriptor(&self) -> PluginDescriptor {
        reordering_descriptor()
    }

    /// Computes a deterministic RCM permutation `perm_to_orig` (`orig_dof = perm_to_orig[new_dof]`)
    /// from the undirected adjacency graph of `matrix`.
    pub fn compute_rcm_permutation(matrix: &CscMatrix) -> Vec<usize> {
        let n = matrix.nrows();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for col in 0..n {
            for idx in matrix.col_ptrs()[col]..matrix.col_ptrs()[col + 1] {
                let row = matrix.row_indices()[idx];
                if row != col {
                    adj[row].push(col);
                    adj[col].push(row);
                }
            }
        }
        for neighbors in &mut adj {
            neighbors.sort_unstable();
            neighbors.dedup();
        }
        let degrees: Vec<usize> = adj.iter().map(Vec::len).collect();
        for neighbors in &mut adj {
            neighbors.sort_by_key(|&v| (degrees[v], v));
        }

        let mut visited = vec![false; n];
        let mut cm_order = Vec::with_capacity(n);

        while cm_order.len() < n {
            // Find unvisited node with smallest (degree, index) as component seed.
            let mut seed = 0usize;
            let mut best_key = (usize::MAX, usize::MAX);
            for v in 0..n {
                if !visited[v] {
                    let key = (degrees[v], v);
                    if key < best_key {
                        best_key = key;
                        seed = v;
                    }
                }
            }

            // Pseudo-peripheral refinement: one BFS from seed to find a deepest, min-degree node.
            let start = find_pseudo_peripheral(seed, &adj, &degrees, &visited);

            let mut queue = VecDeque::new();
            visited[start] = true;
            queue.push_back(start);
            while let Some(u) = queue.pop_front() {
                cm_order.push(u);
                for &w in &adj[u] {
                    if !visited[w] {
                        visited[w] = true;
                        queue.push_back(w);
                    }
                }
            }
        }

        cm_order.reverse();
        cm_order
    }
}

fn find_pseudo_peripheral(
    seed: usize,
    adj: &[Vec<usize>],
    degrees: &[usize],
    global_visited: &[bool],
) -> usize {
    let n = adj.len();
    let mut dist = vec![usize::MAX; n];
    let mut queue = VecDeque::new();
    dist[seed] = 0;
    queue.push_back(seed);
    let mut max_dist = 0usize;
    let mut best_node = seed;
    let mut best_deg = degrees[seed];

    while let Some(u) = queue.pop_front() {
        let du = dist[u];
        if du > max_dist || (du == max_dist && (degrees[u], u) < (best_deg, best_node)) {
            max_dist = du;
            best_node = u;
            best_deg = degrees[u];
        }
        for &w in &adj[u] {
            if !global_visited[w] && dist[w] == usize::MAX {
                dist[w] = du + 1;
                queue.push_back(w);
            }
        }
    }
    best_node
}

impl SystemPass for ReorderingPass {
    fn id(&self) -> &str {
        PASS_REORDERING_ID
    }

    fn forward(&self, sys: ReducedSystem) -> KernelResult<(ReducedSystem, UndoToken)> {
        let n = validate_reduced_system(self.id(), &sys)?;
        let perm_to_orig = Self::compute_rcm_permutation(&sys.matrix);
        let mut orig_to_perm = vec![0usize; n];
        for (new_idx, &orig_idx) in perm_to_orig.iter().enumerate() {
            orig_to_perm[orig_idx] = new_idx;
        }

        let storage = sys.matrix.storage();
        let mut triplets = Vec::with_capacity(sys.matrix.nnz());
        for col in 0..n {
            let pc = orig_to_perm[col];
            for idx in sys.matrix.col_ptrs()[col]..sys.matrix.col_ptrs()[col + 1] {
                let row = sys.matrix.row_indices()[idx];
                let pr = orig_to_perm[row];
                let val = sys.matrix.values()[idx];
                match storage {
                    MatrixStorage::General => triplets.push((pr, pc, val)),
                    MatrixStorage::SymmetricLower => triplets.push((pr.max(pc), pr.min(pc), val)),
                    MatrixStorage::SymmetricUpper => triplets.push((pr.min(pc), pr.max(pc), val)),
                }
            }
        }

        let k_perm = CscMatrix::from_triplets(n, n, storage, &triplets)?;
        let mut rhs_perm = vec![0.0_f64; n];
        for orig_i in 0..n {
            rhs_perm[orig_to_perm[orig_i]] = sys.rhs[orig_i];
        }

        let before_versions = sys.versions;
        let after_versions = before_versions.bump_pattern().bump_rhs_only();

        let reduced = ReducedSystem {
            versions: after_versions,
            subcase_id: sys.subcase_id,
            matrix: k_perm,
            rhs: rhs_perm,
            properties: sys.properties,
            active_dof_count: n,
        };
        let token = UndoToken {
            pass_id: self.id().to_string(),
            before_versions,
            after_versions,
            subcase_id: sys.subcase_id,
            payload: UndoPayload::Permutation { perm_to_orig },
        };
        Ok((reduced, token))
    }

    fn backward(&self, sol: SystemSolution, token: &UndoToken) -> KernelResult<SystemSolution> {
        validate_backward_token(self.id(), &sol, token)?;
        let perm_to_orig = match &token.payload {
            UndoPayload::Permutation { perm_to_orig } => perm_to_orig,
            _ => {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    "UndoToken payload mismatch in ReorderingPass",
                ));
            }
        };
        let n = perm_to_orig.len();
        if sol.u.len() != n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                format!(
                    "ReorderingPass solution length {} != permutation length {}",
                    sol.u.len(),
                    n
                ),
            ));
        }

        let mut u_orig = vec![0.0_f64; n];
        let mut seen = vec![false; n];
        for (new_idx, &orig_idx) in perm_to_orig.iter().enumerate() {
            if orig_idx >= n || seen[orig_idx] {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    format!("Corrupted permutation index {} in ReorderingPass", orig_idx),
                ));
            }
            u_orig[orig_idx] = sol.u[new_idx];
            seen[orig_idx] = true;
        }
        Ok(SystemSolution {
            versions: token.before_versions,
            subcase_id: sol.subcase_id,
            u: u_orig,
            lambda_support: sol.lambda_support,
            lambda_mpc: sol.lambda_mpc,
        })
    }
}

// ============================================================================
// 8. VerifyMatrixPass (`pass.verify_matrix`)
// ============================================================================

/// Configuration for `VerifyMatrixPass`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VerifyMatrixConfig {
    pub require_symmetric: bool,
    pub symmetry_tol: f64,
    pub zero_diag_tol: f64,
    pub reject_zero_diagonal: bool,
}

impl Default for VerifyMatrixConfig {
    fn default() -> Self {
        Self {
            require_symmetric: false,
            symmetry_tol: 1e-12,
            zero_diag_tol: 1e-15,
            reject_zero_diagonal: false,
        }
    }
}

/// Diagnostic summary produced by `VerifyMatrixPass::forward`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MatrixVerificationReport {
    pub dim: usize,
    pub nnz: usize,
    pub norm_inf: f64,
    /// `||K - K^T||_inf` (0.0 for half-triangle symmetric storage).
    pub symmetry_error_inf: f64,
    pub is_symmetric: bool,
    pub zero_diagonal_dofs: Vec<usize>,
    /// Rough diagonal condition indicator `max(|K_ii|) / min(|K_ii|)` over non-zero diagonals.
    pub rough_condition_indicator: f64,
}

#[derive(Debug, Clone, Copy)]
struct VerifyMatrixUndo {
    dim: usize,
}

/// Non-mutating verification pass inspecting NaN/Inf, symmetry `||K - K^T||_inf`,
/// zero diagonal pivots, and rough diagonal condition indicator.
pub struct VerifyMatrixPass {
    config: VerifyMatrixConfig,
    last_report: Mutex<Option<MatrixVerificationReport>>,
}

impl Default for VerifyMatrixPass {
    fn default() -> Self {
        Self::new(VerifyMatrixConfig::default()).expect("default VerifyMatrixConfig is valid")
    }
}

impl VerifyMatrixPass {
    pub fn new(config: VerifyMatrixConfig) -> KernelResult<Self> {
        if !config.symmetry_tol.is_finite() || config.symmetry_tol < 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "VerifyMatrixConfig symmetry_tol must be finite and non-negative",
            ));
        }
        if !config.zero_diag_tol.is_finite() || config.zero_diag_tol < 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                "VerifyMatrixConfig zero_diag_tol must be finite and non-negative",
            ));
        }
        Ok(Self {
            config,
            last_report: Mutex::new(None),
        })
    }

    pub fn last_report(&self) -> Option<MatrixVerificationReport> {
        self.last_report.lock().ok().and_then(|g| g.clone())
    }

    pub fn descriptor(&self) -> PluginDescriptor {
        verify_matrix_descriptor()
    }
}

fn lookup_csc(matrix: &CscMatrix, row: usize, col: usize) -> f64 {
    let start = matrix.col_ptrs()[col];
    let end = matrix.col_ptrs()[col + 1];
    let rows = &matrix.row_indices()[start..end];
    match rows.binary_search(&row) {
        Ok(offset) => matrix.values()[start + offset],
        Err(_) => 0.0,
    }
}

impl SystemPass for VerifyMatrixPass {
    fn id(&self) -> &str {
        PASS_VERIFY_MATRIX_ID
    }

    fn forward(&self, sys: ReducedSystem) -> KernelResult<(ReducedSystem, UndoToken)> {
        let n = validate_reduced_system(self.id(), &sys)?;
        let norm_inf = sys.matrix.norm_inf();

        // Compute ||K - K^T||_inf.
        let symmetry_error_inf = if sys.matrix.storage() != MatrixStorage::General {
            0.0
        } else {
            let mut row_diff_sums = vec![0.0_f64; n];
            for col in 0..n {
                for idx in sys.matrix.col_ptrs()[col]..sys.matrix.col_ptrs()[col + 1] {
                    let row = sys.matrix.row_indices()[idx];
                    if row != col {
                        let a_rc = sys.matrix.values()[idx];
                        let a_cr = lookup_csc(&sys.matrix, col, row);
                        let diff = (a_rc - a_cr).abs();
                        row_diff_sums[row] += diff;
                        // If (col, row) is structurally absent, its counterpart row `col`
                        // also has |(K - K^T)_{col, row}| = |a_rc|.
                        if a_cr == 0.0 && a_rc != 0.0 {
                            let start_r = sys.matrix.col_ptrs()[row];
                            let end_r = sys.matrix.col_ptrs()[row + 1];
                            if sys.matrix.row_indices()[start_r..end_r]
                                .binary_search(&col)
                                .is_err()
                            {
                                row_diff_sums[col] += diff;
                            }
                        }
                    }
                }
            }
            row_diff_sums.into_iter().fold(0.0_f64, f64::max)
        };

        let is_symmetric = symmetry_error_inf <= self.config.symmetry_tol * (1.0 + norm_inf);

        let diag = extract_diagonal(&sys.matrix);
        let mut zero_diagonal_dofs = Vec::new();
        let mut max_d = 0.0_f64;
        let mut min_pos_d = f64::INFINITY;
        for (i, &d) in diag.iter().enumerate() {
            let a = d.abs();
            if a <= self.config.zero_diag_tol {
                zero_diagonal_dofs.push(i);
            } else {
                max_d = max_d.max(a);
                min_pos_d = min_pos_d.min(a);
            }
        }
        let rough_condition_indicator = if n == 0 {
            1.0
        } else if !zero_diagonal_dofs.is_empty() || !min_pos_d.is_finite() {
            f64::INFINITY
        } else {
            max_d / min_pos_d
        };

        let report = MatrixVerificationReport {
            dim: n,
            nnz: sys.matrix.nnz(),
            norm_inf,
            symmetry_error_inf,
            is_symmetric,
            zero_diagonal_dofs: zero_diagonal_dofs.clone(),
            rough_condition_indicator,
        };
        if let Ok(mut guard) = self.last_report.lock() {
            *guard = Some(report);
        }

        let should_reject_asym = self.config.require_symmetric
            || sys.properties.symmetry == Symmetry::Symmetric;
        if should_reject_asym && !is_symmetric {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::CAPABILITY_MISMATCH,
                format!(
                    "VerifyMatrixPass failed symmetry check: ||K - K^T||_inf = {} > tol * (1 + ||K||_inf)",
                    symmetry_error_inf
                ),
            )
            .with_context_f64("symmetry_error_inf", symmetry_error_inf)
            .with_context_f64("norm_inf", norm_inf));
        }

        if self.config.reject_zero_diagonal && !zero_diagonal_dofs.is_empty() {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::NUMERICAL_FAILURE,
                format!(
                    "VerifyMatrixPass detected {} zero/near-zero diagonal pivot(s): {:?}",
                    zero_diagonal_dofs.len(),
                    zero_diagonal_dofs
                ),
            )
            .with_context("zero_diagonal_dofs", serde_json::json!(zero_diagonal_dofs)));
        }

        let token = UndoToken {
            pass_id: self.id().to_string(),
            before_versions: sys.versions,
            after_versions: sys.versions,
            subcase_id: sys.subcase_id,
            payload: UndoPayload::Custom(Arc::new(VerifyMatrixUndo { dim: n })),
        };
        Ok((sys, token))
    }

    fn backward(&self, mut sol: SystemSolution, token: &UndoToken) -> KernelResult<SystemSolution> {
        validate_backward_token(self.id(), &sol, token)?;
        let undo = match &token.payload {
            UndoPayload::Custom(any) => any.downcast_ref::<VerifyMatrixUndo>().ok_or_else(|| {
                domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    "UndoToken payload mismatch in VerifyMatrixPass",
                )
            })?,
            _ => {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    "UndoToken payload mismatch in VerifyMatrixPass",
                ));
            }
        };
        if sol.u.len() != undo.dim {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::UndoTokenMismatch,
                format!(
                    "VerifyMatrixPass solution length {} != expected {}",
                    sol.u.len(),
                    undo.dim
                ),
            ));
        }
        sol.versions = token.before_versions;
        Ok(sol)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kits::variational::mesh::{FrameId, FrameKind, LocalFrame, NodeId};
    use std::collections::BTreeMap;

    #[test]
    fn local_frame_rotation_from_mesh_rotates_trans_and_rot_dofs_and_round_trips() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let frame = LocalFrame {
            id: FrameId(1),
            kind: FrameKind::Rectangular,
            origin: [0.0; 3],
            // 45 deg rotation in XZ plane: e1 = (s, 0, -s), e2 = (0, 1, 0), e3 = (s, 0, s)
            axes: [[s, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, s]],
        };
        let mesh = MeshIR {
            coords: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 1.0]],
            frames: BTreeMap::from([(FrameId(1), frame)]),
            node_frames: BTreeMap::from([(NodeId(1), FrameId(1))]),
            ..Default::default()
        };

        let mut b = DofLayoutBuilder::new();
        for kind in [DofKind::Tx, DofKind::Ty, DofKind::Tz] {
            b.activate(DofOwner::Node(NodeId(0)), kind);
        }
        for kind in [
            DofKind::Tx,
            DofKind::Ty,
            DofKind::Tz,
            DofKind::Rx,
            DofKind::Ry,
            DofKind::Rz,
        ] {
            b.activate(DofOwner::Node(NodeId(1)), kind);
        }
        let layout = b.build_serial();

        let pass = LocalFrameRotationPass::from_mesh(&mesh, &layout).unwrap();
        assert!(!pass.is_empty());

        // Pure local-z reaction force and local-x moment at node 1.
        let mut r_loc = vec![0.0; layout.num_dofs()];
        r_loc[layout.node_dof(NodeId(0), DofKind::Tx).unwrap()] = -10.0;
        r_loc[layout.node_dof(NodeId(1), DofKind::Tz).unwrap()] = 10.0;
        r_loc[layout.node_dof(NodeId(1), DofKind::Rx).unwrap()] = 4.0;

        let r_glob = pass.local_to_global(&r_loc).unwrap();
        // Node 0 unchanged (CD=0).
        assert!((r_glob[layout.node_dof(NodeId(0), DofKind::Tx).unwrap()] + 10.0).abs() < 1e-15);
        // Node 1 force: 10 * e3 = (10*s, 0, 10*s).
        assert!(
            (r_glob[layout.node_dof(NodeId(1), DofKind::Tx).unwrap()] - 10.0 * s).abs() < 1e-14
        );
        assert!(r_glob[layout.node_dof(NodeId(1), DofKind::Ty).unwrap()].abs() < 1e-15);
        assert!(
            (r_glob[layout.node_dof(NodeId(1), DofKind::Tz).unwrap()] - 10.0 * s).abs() < 1e-14
        );
        // Node 1 moment: 4 * e1 = (4*s, 0, -4*s).
        assert!(
            (r_glob[layout.node_dof(NodeId(1), DofKind::Rx).unwrap()] - 4.0 * s).abs() < 1e-14
        );
        assert!(
            (r_glob[layout.node_dof(NodeId(1), DofKind::Rz).unwrap()] + 4.0 * s).abs() < 1e-14
        );

        // Round-trip global -> local restores exact r_loc.
        let r_back = pass.global_to_local(&r_glob).unwrap();
        for (a, b) in r_loc.iter().zip(r_back.iter()) {
            assert!((a - b).abs() < 1e-14);
        }
    }
}
