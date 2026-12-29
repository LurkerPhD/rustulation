//! Physical space vs solve space separation, bidirectional `SystemPass` + `UndoToken`
//! + `RecoveryStack`, reaction sign conventions, and static equilibrium self-check.
//!
//! ## Equilibrium & Reaction Sign Convention (§4.3)
//! `f_int(u) - f_ext + C^T lambda = 0`
//! - Constraint force exerted ON the structure is `-C^T lambda`.
//! - Original-space residual: `r = f_int(u) - f_ext`.
//! - Internal MPC force: `q_m = -C_m^T lambda_m`.
//! - Support reaction force: `R_s = r - q_m = r + C_m^T lambda_m` (extracted on support DOFs).
//! - Penalty multiplier: `lambda = alpha * (C u - g)`.

use std::collections::HashMap;

use kernel::data_plane::{CscMatrix, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::SystemProperties;
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};

pub use kits::algebra::{
    compute_penalty_multipliers, compute_support_reactions, linear_backward_error, RecoveryStack,
    ReducedSystem, SystemPass, SystemSolution, UndoPayload, UndoToken,
};
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};

use crate::case::{ConstraintRowKind, ConstraintSet};
use crate::dof::{ConstraintId, DofKind, DofLayout, DofLayoutBuilder, DofOwner};
use crate::mesh::MeshIR;

/// Untransformed physical-space algebraic system retained for exact reaction recovery.
#[derive(Debug, Clone)]
pub struct PhysicalSystem {
    pub versions: VersionChain,
    pub subcase_id: u32,
    pub dof_layout: DofLayout,
    /// Original untransformed stiffness matrix `K` (or tangent at converged state).
    pub stiffness: CscMatrix,
    /// External nodal load vector `f_ext` in physical DOFs.
    pub f_ext: Vec<f64>,
    /// Support constraints `C_s u = g_s`.
    pub constraints_support: Option<(CscMatrix, Vec<f64>)>,
    /// Internal MPC constraints `C_m u = g_m`.
    pub constraints_mpc: Option<(CscMatrix, Vec<f64>)>,
    pub properties: SystemProperties,
}

impl PhysicalSystem {
    /// Converts this physical system into an initial untransformed `ReducedSystem`.
    pub fn into_initial_reduced(&self) -> ReducedSystem {
        ReducedSystem {
            versions: self.versions,
            subcase_id: self.subcase_id,
            matrix: self.stiffness.clone(),
            rhs: self.f_ext.clone(),
            properties: self.properties.clone(),
            active_dof_count: self.stiffness.ncols(),
        }
    }
}

/// Tolerance used when deduplicating identical single-term SPC rows on the same DOF.
const DUPLICATE_PRESCRIBED_TOL: f64 = 1e-12;

/// Extracts `(dof_idx, prescribed_value)` pairs from a single-term Support [`ConstraintSet`]
/// and [`DofLayout`] for feeding into L2 `plugin_solvers::SpcEliminationPass::try_new`.
///
/// Rejects multi-term or `InternalMpc` rows with `CAPABILITY_MISMATCH`.
pub fn extract_spc_prescribed(
    cset: &ConstraintSet,
    layout: &DofLayout,
) -> KernelResult<Vec<(usize, f64)>> {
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
                format!("Non-finite coefficient or RHS in SPC row {:?}", row.id),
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
                format!("Prescribed value overflow in SPC row {:?}", row.id),
            )
            .with_context_u64("constraint_id", u64::from(row.id.0)));
        }
        prescribed.push((dof_idx, g));
    }
    Ok(prescribed)
}

/// Extracts algebraic support `(C_s, g_s)` and internal MPC `(C_m, g_m)` matrices from a
/// FEM [`ConstraintSet`] and [`DofLayout`] for feeding into L2 constraint passes
/// (`EliminationConstraintPass`, `PenaltyConstraintPass`, `LagrangeConstraintPass`).
pub fn extract_constraint_matrices(
    cset: &ConstraintSet,
    layout: &DofLayout,
) -> KernelResult<(Option<(CscMatrix, Vec<f64>)>, Option<(CscMatrix, Vec<f64>)>)> {
    let n = layout.num_dofs();
    let mut s_triplets = Vec::new();
    let mut g_s = Vec::new();
    let mut m_triplets = Vec::new();
    let mut g_m = Vec::new();
    let mut seen_single_spc: HashMap<usize, f64> = HashMap::new();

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

/// Extracts orthogonal `(dof_indices, row_major_R)` rotation blocks from `mesh.node_frames` (`CD`
/// frames) and [`DofLayout`] for feeding into L2 `plugin_solvers::LocalFrameRotationPass::try_new`.
pub fn extract_local_frame_blocks(
    mesh: &MeshIR,
    layout: &DofLayout,
) -> KernelResult<Vec<(Vec<usize>, Vec<f64>)>> {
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
                let r2 = vec![basis[0][0], basis[1][0], basis[0][1], basis[1][1]];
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
    Ok(blocks)
}

/// Builds an augmented heterogeneous [`DofLayout`] adding `DofOwner::Constraint(cid)` multiplier
/// DOFs alongside existing primal DOFs (§4.2).
pub fn augment_lagrange_dof_layout(base: &DofLayout, constraint_ids: &[ConstraintId]) -> DofLayout {
    let mut builder = DofLayoutBuilder::new();
    for key in base.keys() {
        builder.activate(key.owner, key.kind);
    }
    for &cid in constraint_ids {
        builder.activate(DofOwner::Constraint(cid), DofKind::LagrangeMultiplier);
    }
    builder.build_serial()
}

/// Result of §7.2 global static equilibrium check (`e_F`, `e_M`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EquilibriumMetrics {
    pub force_sum: [f64; 3],
    pub moment_sum: [f64; 3],
    pub force_error: f64,
    pub moment_error: f64,
}

/// Computes normalized force and moment equilibrium errors `e_F` and `e_M` per §7.2.
///
/// Each entry in `nodal_actions` is `(position_x, force_F, moment_M)` containing ALL
/// external loads and recovered support reactions in a common global Cartesian frame.
/// Rejects any non-finite input or result per §7.2.
pub fn compute_equilibrium_metrics(
    origin: [f64; 3],
    nodal_actions: &[([f64; 3], [f64; 3], [f64; 3])],
    char_force_f0: f64,
    char_length_l0: f64,
) -> KernelResult<EquilibriumMetrics> {
    if !char_force_f0.is_finite() || !char_length_l0.is_finite() {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            "Characteristic force F0 and length L0 must be finite",
        ));
    }
    if char_force_f0 <= 0.0 || char_length_l0 <= 0.0 {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::InvalidMaterialParams,
            "Characteristic force F0 and length L0 must be strictly positive",
        ));
    }
    if origin.iter().any(|v| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            "Non-finite origin coordinate in compute_equilibrium_metrics",
        ));
    }

    let mut f_sum = [0.0; 3];
    let mut m_sum = [0.0; 3];
    let mut f_abs_sum = 0.0;
    let mut m_abs_sum = 0.0;

    for &(x, f, m) in nodal_actions {
        if x.iter().any(|v| !v.is_finite())
            || f.iter().any(|v| !v.is_finite())
            || m.iter().any(|v| !v.is_finite())
        {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite position, force, or moment in compute_equilibrium_metrics",
            ));
        }
        let r = [x[0] - origin[0], x[1] - origin[1], x[2] - origin[2]];
        let rxf = [
            r[1] * f[2] - r[2] * f[1],
            r[2] * f[0] - r[0] * f[2],
            r[0] * f[1] - r[1] * f[0],
        ];
        for k in 0..3 {
            f_sum[k] += f[k];
            m_sum[k] += rxf[k] + m[k];
        }
        f_abs_sum += (f[0] * f[0] + f[1] * f[1] + f[2] * f[2]).sqrt();
        m_abs_sum += (rxf[0] * rxf[0] + rxf[1] * rxf[1] + rxf[2] * rxf[2]).sqrt()
            + (m[0] * m[0] + m[1] * m[1] + m[2] * m[2]).sqrt();
    }

    let f_norm = (f_sum[0] * f_sum[0] + f_sum[1] * f_sum[1] + f_sum[2] * f_sum[2]).sqrt();
    let m_norm = (m_sum[0] * m_sum[0] + m_sum[1] * m_sum[1] + m_sum[2] * m_sum[2]).sqrt();

    let force_error = f_norm / char_force_f0.max(f_abs_sum);
    let moment_error = m_norm / (char_force_f0 * char_length_l0).max(m_abs_sum);
    if !force_error.is_finite() || !moment_error.is_finite() {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            "Non-finite equilibrium metric computed",
        ));
    }

    Ok(EquilibriumMetrics {
        force_sum: f_sum,
        moment_sum: m_sum,
        force_error,
        moment_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use kernel::data_plane::MatrixStorage;

    struct DummyScalePass {
        factor: f64,
    }

    impl SystemPass for DummyScalePass {
        fn id(&self) -> &str {
            "pass.dummy_scale"
        }

        fn forward(&self, mut sys: ReducedSystem) -> KernelResult<(ReducedSystem, UndoToken)> {
            let before = sys.versions;
            let after = before.bump_numeric();
            sys.versions = after;
            let n = sys.rhs.len();
            let token = UndoToken {
                pass_id: self.id().to_string(),
                before_versions: before,
                after_versions: after,
                subcase_id: sys.subcase_id,
                payload: UndoPayload::Scaling {
                    row_scale: vec![1.0; n],
                    col_scale: vec![self.factor; n],
                },
            };
            Ok((sys, token))
        }

        fn backward(
            &self,
            mut sol: SystemSolution,
            token: &UndoToken,
        ) -> KernelResult<SystemSolution> {
            if let UndoPayload::Scaling { col_scale, .. } = &token.payload {
                for (u, &c) in sol.u.iter_mut().zip(col_scale.iter()) {
                    *u *= c;
                }
            }
            Ok(sol)
        }
    }

    #[test]
    fn recovery_stack_unwinds_lifo_and_rejects_mismatched_version_or_subcase() {
        let v0 = VersionChain::new();
        let mat = CscMatrix::from_triplets(2, 2, MatrixStorage::General, &[(0, 0, 1.0), (1, 1, 1.0)])
            .unwrap();
        let sys = ReducedSystem {
            versions: v0,
            subcase_id: 1,
            matrix: mat,
            rhs: vec![1.0, 2.0],
            properties: SystemProperties::default(),
            active_dof_count: 2,
        };

        let p1 = Arc::new(DummyScalePass { factor: 2.0 });
        let p2 = Arc::new(DummyScalePass { factor: 3.0 });
        let (sys1, t1) = p1.forward(sys).unwrap();
        let (sys2, t2) = p2.forward(sys1).unwrap();

        let mut stack = RecoveryStack::new();
        stack.push(p1, t1);
        stack.push(p2, t2);

        let sol = SystemSolution {
            versions: sys2.versions,
            subcase_id: 1,
            u: vec![1.0, 2.0],
            lambda_support: None,
            lambda_mpc: None,
        };
        let recovered = stack.recover(sol.clone()).unwrap();
        assert_eq!(recovered.u, vec![6.0, 12.0]);
        assert_eq!(recovered.versions, v0);

        // Wrong subcase is rejected.
        let mut wrong_sc = sol.clone();
        wrong_sc.subcase_id = 2;
        assert_eq!(
            stack.recover(wrong_sc).unwrap_err().code.as_str(),
            DomainErrorCode::UndoTokenMismatch.as_str()
        );

        // Wrong version is rejected.
        let mut wrong_ver = sol;
        wrong_ver.versions = wrong_ver.versions.bump_numeric();
        assert_eq!(
            stack.recover(wrong_ver).unwrap_err().code.as_str(),
            DomainErrorCode::UndoTokenMismatch.as_str()
        );
    }

    #[test]
    fn reaction_sign_convention_matches_equilibrium_with_mpc() {
        // 3-DOF 1D bar with two springs (k=1) connected by MPC u1 - u2 = 0:
        // Spring 1 between DOF 0 and 1, Spring 2 between DOF 2 and 3 (fixed at 0, force +10 at 3).
        // u = [0, 10, 10, 20], f_int = [-10, 10, -10, 10], f_ext = [0, 0, 0, 10].
        // Equilibrium: f_int - f_ext + C_s^T lam_s + C_m^T lam_m = 0
        // C_m = [0, 1, -1, 0], so C_m^T lam_m = [0, lam_m, -lam_m, 0].
        // At DOF 1: 10 - 0 + lam_m = 0 => lam_m = -10.
        // Internal force q_m = -C_m^T lam_m = [0, 10, -10, 0].
        // Support reaction R_s = (f_int - f_ext) - q_m = [-10, 0, 0, 0].
        let f_int = [-10.0, 10.0, -10.0, 10.0];
        let f_ext = [0.0, 0.0, 0.0, 10.0];
        let c_m = CscMatrix::from_triplets(
            1,
            4,
            MatrixStorage::General,
            &[(0, 1, 1.0), (0, 2, -1.0)],
        )
        .unwrap();
        let lambda_m = [-10.0];
        let r_s = compute_support_reactions(&f_int, &f_ext, Some(&c_m), Some(&lambda_m)).unwrap();
        assert_eq!(r_s, vec![-10.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn backward_error_and_equilibrium_reject_non_finite_and_len_mismatch() {
        let eye2 = CscMatrix::from_triplets(
            2,
            2,
            MatrixStorage::General,
            &[(0, 0, 1.0), (1, 1, 1.0)],
        )
        .unwrap();

        // NaN in x MUST fail with NonFiniteValue, never return Ok(0.0).
        let err_nan_x = linear_backward_error(&eye2, &[f64::NAN, 0.0], &[1.0, 0.0]).unwrap_err();
        assert_eq!(err_nan_x.code.as_str(), DomainErrorCode::NonFiniteValue.as_str());

        // Inf in b MUST fail with NonFiniteValue.
        let err_inf_b = linear_backward_error(&eye2, &[1.0, 0.0], &[f64::INFINITY, 0.0]).unwrap_err();
        assert_eq!(err_inf_b.code.as_str(), DomainErrorCode::NonFiniteValue.as_str());

        // Mismatched b length MUST fail.
        assert!(linear_backward_error(&eye2, &[1.0, 0.0], &[1.0]).is_err());

        // Non-finite F0, L0, origin, or nodal actions MUST fail with NonFiniteValue.
        assert_eq!(
            compute_equilibrium_metrics([0.0; 3], &[], f64::NAN, 1.0)
                .unwrap_err()
                .code
                .as_str(),
            DomainErrorCode::NonFiniteValue.as_str()
        );
        assert_eq!(
            compute_equilibrium_metrics([0.0; 3], &[], 1.0, f64::INFINITY)
                .unwrap_err()
                .code
                .as_str(),
            DomainErrorCode::NonFiniteValue.as_str()
        );
        assert_eq!(
            compute_equilibrium_metrics(
                [0.0; 3],
                &[([0.0; 3], [f64::NAN, 0.0, 0.0], [0.0; 3])],
                1.0,
                1.0
            )
            .unwrap_err()
            .code
            .as_str(),
            DomainErrorCode::NonFiniteValue.as_str()
        );
    }
}
