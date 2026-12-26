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

use std::any::Any;
use std::sync::Arc;

use kernel::data_plane::CscMatrix;
use kernel::pass::VersionChain;
use kernel::plugin::SystemProperties;
use kernel::telemetry::KernelResult;

use crate::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use crate::variational::dof::DofLayout;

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

/// Transformed solve-space system passed through `SystemPass` stages and linear solvers.
#[derive(Debug, Clone)]
pub struct ReducedSystem {
    pub versions: VersionChain,
    pub subcase_id: u32,
    pub matrix: CscMatrix,
    pub rhs: Vec<f64>,
    pub properties: SystemProperties,
    pub active_dof_count: usize,
}

/// Solution vector carried backward through `RecoveryStack` from solve space to physical space.
#[derive(Debug, Clone, PartialEq)]
pub struct SystemSolution {
    pub versions: VersionChain,
    pub subcase_id: u32,
    pub u: Vec<f64>,
    pub lambda_support: Option<Vec<f64>>,
    pub lambda_mpc: Option<Vec<f64>>,
}

/// Structured inverse-transform data carried inside an `UndoToken`.
#[derive(Clone)]
pub enum UndoPayload {
    /// Prescribed DOF elimination (`K_ff u_f = f_f - K_fc g`).
    DofElimination {
        full_dim: usize,
        free_to_full: Vec<usize>,
        prescribed: Vec<(usize, f64)>,
    },
    /// Lagrange multiplier augmentation splitting primal DOFs and multipliers.
    LagrangeAugmentation {
        primal_dim: usize,
        support_range: Option<(usize, usize)>,
        mpc_range: Option<(usize, usize)>,
    },
    /// Diagonal row/column equilibration scaling (`D_r A D_c y = D_r b`, `u = D_c y`).
    Scaling {
        row_scale: Vec<f64>,
        col_scale: Vec<f64>,
    },
    /// Symmetric or unsymmetric DOF permutation.
    Permutation {
        perm_to_orig: Vec<usize>,
    },
    /// Orthogonal local coordinate frame rotation blocks `(dof_indices, row_major_R)`.
    LocalRotation {
        blocks: Vec<(Vec<usize>, Vec<f64>)>,
    },
    /// Extension point for custom passes without modifying `kits`.
    Custom(Arc<dyn Any + Send + Sync>),
}

/// Version- and subcase-stamped undo token produced by `SystemPass::forward`.
#[derive(Clone)]
pub struct UndoToken {
    pub pass_id: String,
    pub before_versions: VersionChain,
    pub after_versions: VersionChain,
    pub subcase_id: u32,
    pub payload: UndoPayload,
}

/// Bidirectional algebraic system transformation pass (LLVM-style forward + recovery).
pub trait SystemPass: Send + Sync {
    fn id(&self) -> &str;

    fn forward(&self, sys: ReducedSystem) -> KernelResult<(ReducedSystem, UndoToken)>;

    fn backward(&self, sol: SystemSolution, token: &UndoToken) -> KernelResult<SystemSolution>;
}

/// Strictly LIFO recovery stack that unwinds `SystemPass` transforms while forbidding
/// cross-version or cross-subcase token misuse.
#[derive(Default)]
pub struct RecoveryStack {
    frames: Vec<(Arc<dyn SystemPass>, UndoToken)>,
}

impl RecoveryStack {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, pass: Arc<dyn SystemPass>, token: UndoToken) {
        self.frames.push((pass, token));
    }

    pub fn len(&self) -> usize {
        self.frames.len()
    }

    pub fn is_empty(&self) -> bool {
        self.frames.is_empty()
    }

    /// Recovers full physical-space displacements and available multipliers in strict reverse order.
    pub fn recover(&self, mut sol: SystemSolution) -> KernelResult<SystemSolution> {
        for (pass, token) in self.frames.iter().rev() {
            if sol.subcase_id != token.subcase_id {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::UndoTokenMismatch,
                    format!(
                        "UndoToken for pass '{}' belongs to subcase {}, cannot recover subcase {}",
                        token.pass_id, token.subcase_id, sol.subcase_id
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
                        "UndoToken for pass '{}' version mismatch (expected numeric {:?}/rhs {:?}, got {:?}/{:?})",
                        token.pass_id,
                        token.after_versions.numeric.id,
                        token.after_versions.rhs.id,
                        sol.versions.numeric.id,
                        sol.versions.rhs.id
                    ),
                ));
            }
            sol = pass.backward(sol, token)?;
            sol.versions = token.before_versions;
        }
        Ok(sol)
    }
}

/// Computes support reactions `R_s = (f_int - f_ext) - q_m` where `q_m = -C_m^T lambda_m`.
///
/// Follows the exact §4.3 convention `f_int - f_ext + C^T lambda = 0`.
pub fn compute_support_reactions(
    f_int: &[f64],
    f_ext: &[f64],
    c_m: Option<&CscMatrix>,
    lambda_m: Option<&[f64]>,
) -> KernelResult<Vec<f64>> {
    if f_int.len() != f_ext.len() {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::InvalidTopology,
            format!(
                "f_int length {} != f_ext length {}",
                f_int.len(),
                f_ext.len()
            ),
        ));
    }
    if f_int.iter().any(|v| !v.is_finite()) || f_ext.iter().any(|v| !v.is_finite()) {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            "Non-finite value in f_int or f_ext during reaction recovery",
        ));
    }

    let n = f_int.len();
    let mut r_s: Vec<f64> = f_int
        .iter()
        .zip(f_ext.iter())
        .map(|(fi, fe)| fi - fe)
        .collect();

    match (c_m, lambda_m) {
        (Some(cm), Some(lm)) => {
            let mut cm_t_lm = vec![0.0; n];
            cm.spmv_transpose(lm, &mut cm_t_lm)?;
            // q_m = -C_m^T lambda_m => R_s = r - q_m = r + C_m^T lambda_m
            for i in 0..n {
                r_s[i] += cm_t_lm[i];
            }
        }
        (None, None) => {}
        _ => {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::AmbiguousReactionDistribution,
                "Both C_m and lambda_m must be provided together to separate internal MPC forces",
            ));
        }
    }

    Ok(r_s)
}

/// Computes penalty method Lagrange multipliers `lambda = alpha * (C u - g)`.
pub fn compute_penalty_multipliers(
    c: &CscMatrix,
    u: &[f64],
    g: &[f64],
    alpha: f64,
) -> KernelResult<Vec<f64>> {
    if g.len() != c.nrows() {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::InvalidTopology,
            format!("Constraint RHS length {} != C.nrows() {}", g.len(), c.nrows()),
        ));
    }
    let mut cu = vec![0.0; c.nrows()];
    c.spmv(u, &mut cu)?;
    Ok(cu
        .into_iter()
        .zip(g.iter())
        .map(|(v, &gi)| alpha * (v - gi))
        .collect())
}

/// Result of §7.2 global static equilibrium check (`e_F`, `e_M`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EquilibriumMetrics {
    pub force_sum: [f64; 3],
    pub moment_sum: [f64; 3],
    pub force_error: f64,
    pub moment_error: f64,
}

fn max_propagate_nan(a: f64, b: f64) -> f64 {
    if a.is_nan() || b.is_nan() {
        f64::NAN
    } else {
        a.max(b)
    }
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

/// Linear system backward error `||Ax - b||_inf / (||A||_inf ||x||_inf + ||b||_inf)` per §7.2.
///
/// Rejects dimension mismatches and any non-finite entries in `a`, `x`, `b`, or the result.
pub fn linear_backward_error(a: &CscMatrix, x: &[f64], b: &[f64]) -> KernelResult<f64> {
    if b.len() != a.nrows() {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::InvalidTopology,
            format!("RHS length {} != A.nrows() {}", b.len(), a.nrows()),
        ));
    }
    if a.values().iter().any(|v| !v.is_finite())
        || x.iter().any(|v| !v.is_finite())
        || b.iter().any(|v| !v.is_finite())
    {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            "Non-finite entry in A, x, or b during linear_backward_error",
        ));
    }
    let mut ax = vec![0.0; a.nrows()];
    a.spmv(x, &mut ax)?;
    let res_inf = ax
        .iter()
        .zip(b.iter())
        .map(|(v, bi)| (v - bi).abs())
        .fold(0.0_f64, max_propagate_nan);
    let a_inf = a.norm_inf();
    let x_inf = x.iter().map(|v| v.abs()).fold(0.0_f64, max_propagate_nan);
    let b_inf = b.iter().map(|v| v.abs()).fold(0.0_f64, max_propagate_nan);
    let denom = a_inf * x_inf + b_inf;
    if !res_inf.is_finite() || !denom.is_finite() {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            "Non-finite residual or denominator in linear_backward_error",
        ));
    }
    if denom == 0.0 && res_inf == 0.0 {
        return Ok(0.0);
    }
    let err = res_inf / denom;
    if !err.is_finite() {
        return Err(domain_error(
            DOMAIN_VARIATIONAL,
            DomainErrorCode::NonFiniteValue,
            "Non-finite backward error computed",
        ));
    }
    Ok(err)
}

#[cfg(test)]
mod tests {
    use super::*;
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
