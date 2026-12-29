//! Direct complex sparse linear solver for harmonic frequency response (`SOL 108`)
//! gated behind Cargo feature `backend-faer`.
//!
//! Solves the complex sparse linear system:
//!
//! `Z(ω) u(ω) = F(ω)`
//!
//! where `Z(ω) = A(ω) + i B(ω)` with:
//! - `A(ω) = K - ω^2 M`
//! - `B(ω) = g K + ω C` (with `C = α M + β K + C_explicit`)
//!
//! Uses the **exact** real block-2×2 equivalent system:
//!
//! ```text
//! [ A  -B ] [ u_r ] = [ f_r ]
//! [ B   A ] [ u_i ]   [ f_i ]
//! ```
//!
//! solved via our existing `FaerLuSolver` (zero new crate dependencies; preserves the
//! `--no-default-features` firewall 100% cleanly). Symbolic factorization is performed
//! ONCE on the unified sparsity pattern and reused across every excitation frequency in
//! `ComplexHarmonicSweep`, while computing the true complex backward error:
//!
//! `||Z u - F||_inf / (||Z||_inf ||u||_inf + ||F||_inf)`.

use std::collections::BTreeSet;

use kernel::data_plane::{CscMatrix, DeviceKind, MatrixStorage};
use kernel::pass::VersionChain;
use kernel::plugin::{
    CommSideEffect, ExpectedDefiniteness, PluginDescriptor, PluginLifecycle, PrecondRequirement,
    SolverCapability, Symmetry, ThreadSafety, KERNEL_PROTOCOL_VERSION,
};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::algebra::NumericFactor;
use kits::diagnostics::{domain_error, DomainErrorCode, DOMAIN_VARIATIONAL};
use serde::{Deserialize, Serialize};

use crate::faer_llt::LINEAR_SOLVER_SLOT;
use crate::faer_lu::{FaerLuConfig, FaerLuSolver, FaerLuSymbolicFactor};

/// Canonical plugin identifier for the direct complex sparse solver (`SOL 108`).
pub const SOLVER_COMPLEX_DIRECT_ID: &str = "solver.complex_direct";

/// Configuration for `ComplexDirectSolver` and `ComplexHarmonicSweep`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ComplexSolverConfig {
    /// Forces deterministic single-threaded `Par::Seq` execution (§3.6).
    pub deterministic: bool,
    /// Thread budget allocated to the underlying `FaerLuSolver` (`>= 1`).
    pub thread_budget: usize,
    /// Post-factorization numerical singularity probe tolerance passed to `FaerLuConfig`.
    pub singularity_residual_tol: f64,
}

impl Default for ComplexSolverConfig {
    fn default() -> Self {
        Self {
            deterministic: true,
            thread_budget: 1,
            singularity_residual_tol: 1e-6,
        }
    }
}

impl ComplexSolverConfig {
    pub fn validate(&self) -> KernelResult<()> {
        if self.thread_budget == 0 {
            return Err(DiagnosticError::new(
                ErrorDomain::BUDGET,
                ErrorCode::INVALID_ARGUMENT,
                "ComplexSolverConfig thread_budget must be >= 1",
            ));
        }
        if !self.singularity_residual_tol.is_finite() || self.singularity_residual_tol <= 0.0 {
            return Err(DiagnosticError::new(
                ErrorDomain::PLUGIN,
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "ComplexSolverConfig singularity_residual_tol must be finite and > 0, got {}",
                    self.singularity_residual_tol
                ),
            ));
        }
        Ok(())
    }

    fn to_lu_config(&self) -> FaerLuConfig {
        FaerLuConfig {
            deterministic: self.deterministic,
            thread_budget: self.thread_budget,
            singularity_residual_tol: self.singularity_residual_tol,
            ..FaerLuConfig::default()
        }
    }
}

/// Output of a single complex sparse linear solve `Z u = F`.
#[derive(Debug, Clone, PartialEq)]
pub struct ComplexSolveOutput {
    pub u_re: Vec<f64>,
    pub u_im: Vec<f64>,
    /// True complex infinity-norm backward error `||Z u - F||_inf / (||Z||_inf ||u||_inf + ||F||_inf)`.
    pub backward_error: f64,
    /// True complex infinity-norm residual `||Z u - F||_inf`.
    pub residual_inf: f64,
    /// Dimension `n` of the complex linear system.
    pub dim: usize,
}

/// Returns the static `PluginDescriptor` for `solver.complex_direct`.
pub fn complex_direct_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        SOLVER_COMPLEX_DIRECT_ID,
        LINEAR_SOLVER_SLOT,
        env!("CARGO_PKG_VERSION"),
        "Direct complex sparse linear solver (exact real block-2x2 LU via faer) for SOL 108 frequency response",
    );
    desc.protocol_version = KERNEL_PROTOCOL_VERSION;
    desc.param_schema = serde_json::json!({
        "type": "object",
        "properties": {
            "deterministic": { "type": "boolean", "default": true },
            "thread_budget": { "type": "integer", "minimum": 1, "default": 1 },
            "singularity_residual_tol": { "type": "number", "exclusiveMinimum": 0.0, "default": 1e-6 }
        },
        "additionalProperties": false
    });
    desc.provides = vec![
        LINEAR_SOLVER_SLOT.to_string(),
        SOLVER_COMPLEX_DIRECT_ID.to_string(),
    ];
    desc.deterministic = true;
    desc.read_slots = BTreeSet::from(["reduced_system".to_string()]);
    desc.write_slots = BTreeSet::from(["complex_solution".to_string()]);
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc.solver_capability = Some(SolverCapability {
        supported_symmetries: vec![Symmetry::Symmetric, Symmetry::Unsymmetric],
        supported_definiteness: vec![
            ExpectedDefiniteness::PositiveDefinite,
            ExpectedDefiniteness::PositiveSemiDefinite,
            ExpectedDefiniteness::Indefinite,
            ExpectedDefiniteness::Unknown,
        ],
        supports_partial_pivoting: true,
        supports_block_2x2_pivoting: false,
        required_precond: PrecondRequirement::None,
        supported_storages: vec![
            MatrixStorage::General,
            MatrixStorage::SymmetricLower,
            MatrixStorage::SymmetricUpper,
        ],
        supported_devices: vec![DeviceKind::Cpu],
        is_iterative: false,
    });
    desc
}

/// Direct complex sparse linear solver backed by `FaerLuSolver` via exact block-2×2 formulation.
pub struct ComplexDirectSolver {
    config: ComplexSolverConfig,
}

impl Default for ComplexDirectSolver {
    fn default() -> Self {
        Self::new()
    }
}

impl ComplexDirectSolver {
    pub fn new() -> Self {
        Self {
            config: ComplexSolverConfig::default(),
        }
    }

    pub fn with_config(config: ComplexSolverConfig) -> KernelResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    pub fn config(&self) -> &ComplexSolverConfig {
        &self.config
    }

    /// Solves `(A + i B) (u_re + i u_im) = f_re + i f_im` directly via exact real block-2×2 LU.
    ///
    /// Both `a` and `b` may use any `MatrixStorage` (`General`, `SymmetricLower`, `SymmetricUpper`)
    /// and are explicitly expanded to `General` internally.
    pub fn solve_complex(
        &self,
        a: &CscMatrix,
        b: &CscMatrix,
        f_re: &[f64],
        f_im: &[f64],
    ) -> KernelResult<ComplexSolveOutput> {
        let n = a.nrows();
        if a.ncols() != n || b.nrows() != n || b.ncols() != n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "ComplexDirectSolver dimension mismatch: A is {}x{}, B is {}x{}",
                    a.nrows(),
                    a.ncols(),
                    b.nrows(),
                    b.ncols()
                ),
            ));
        }
        if f_re.len() != n || f_im.len() != n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "ComplexDirectSolver RHS mismatch: dim={n}, f_re={}, f_im={}",
                    f_re.len(),
                    f_im.len()
                ),
            ));
        }
        if f_re.iter().chain(f_im.iter()).any(|v| !v.is_finite()) {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite entry in complex RHS vector",
            ));
        }
        if n == 0 {
            return Ok(ComplexSolveOutput {
                u_re: Vec::new(),
                u_im: Vec::new(),
                backward_error: 0.0,
                residual_inf: 0.0,
                dim: 0,
            });
        }

        let a_gen = a.expand_to_general()?;
        let b_gen = b.expand_to_general()?;
        let lu = FaerLuSolver::new(self.config.to_lu_config())?;
        let versions = VersionChain::new();

        let b_is_zero = b_gen.values().iter().all(|&v| v == 0.0);
        let (u_re, u_im) = if b_is_zero {
            let sym = lu.analyze_typed(&a_gen.pattern(), versions.pattern)?;
            let fac = lu.factorize_typed(&sym, &a_gen, versions.numeric)?;
            let mut ur = vec![0.0_f64; n];
            let mut ui = vec![0.0_f64; n];
            fac.solve(f_re, &mut ur)?;
            fac.solve(f_im, &mut ui)?;
            (ur, ui)
        } else {
            let block = build_block_2x2_csc(&a_gen, &b_gen)?;
            let sym = lu.analyze_typed(&block.pattern(), versions.pattern)?;
            let fac = lu.factorize_typed(&sym, &block, versions.numeric)?;
            let mut rhs = Vec::with_capacity(2 * n);
            rhs.extend_from_slice(f_re);
            rhs.extend_from_slice(f_im);
            let mut sol = vec![0.0_f64; 2 * n];
            fac.solve(&rhs, &mut sol)?;
            (sol[..n].to_vec(), sol[n..].to_vec())
        };

        let (residual_inf, backward_error) =
            complex_backward_error(&a_gen, &b_gen, &u_re, &u_im, f_re, f_im)?;
        Ok(ComplexSolveOutput {
            u_re,
            u_im,
            backward_error,
            residual_inf,
            dim: n,
        })
    }
}

/// Reusable harmonic sweep solver for `Z(ω) = (1 + i g) K + i ω C - ω^2 M` across many frequencies.
///
/// Precomputes the union sparsity pattern of `(K, M, C)` and runs `FaerLuSolver::analyze` ONCE,
/// reusing the symbolic ordering & elimination tree for every excitation frequency `ω`.
pub struct ComplexHarmonicSweep {
    dim: usize,
    has_imag: bool,
    lu: FaerLuSolver,
    symbolic: Option<FaerLuSymbolicFactor>,
    /// Union CSC structure of single-block `(n × n)` matrices `A` and `B`.
    single_col_ptrs: Vec<usize>,
    single_row_indices: Vec<usize>,
    /// Values of `K`, `M`, `C` aligned to `(single_col_ptrs, single_row_indices)`.
    k_aligned: Vec<f64>,
    m_aligned: Vec<f64>,
    c_aligned: Vec<f64>,
    /// Prebuilt `2n × 2n` block CSC structure when `has_imag == true`.
    block_col_ptrs: Vec<usize>,
    block_row_indices: Vec<usize>,
    /// For each entry in `block_row_indices`, maps to `(single_idx, block_role)`:
    /// `0 => +A`, `1 => +B`, `2 => -B`.
    block_map: Vec<(usize, u8)>,
    versions: VersionChain,
}

impl ComplexHarmonicSweep {
    /// Prepares a reusable harmonic sweep over `(K, M)` and optional explicit viscous damping `C`.
    ///
    /// `has_damping_hint` indicates whether any damping (`g`, `α`, `β`, or `C`) will be active;
    /// when `false`, uses the faster `n × n` real LU path (symbolic analyzed once).
    pub fn new(
        k: &CscMatrix,
        m: &CscMatrix,
        c_explicit: Option<&CscMatrix>,
        has_damping_hint: bool,
        config: ComplexSolverConfig,
    ) -> KernelResult<Self> {
        config.validate()?;
        let n = k.nrows();
        if k.ncols() != n || m.nrows() != n || m.ncols() != n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "ComplexHarmonicSweep dimension mismatch: K is {}x{}, M is {}x{}",
                    k.nrows(),
                    k.ncols(),
                    m.nrows(),
                    m.ncols()
                ),
            ));
        }
        if let Some(c) = c_explicit {
            if c.nrows() != n || c.ncols() != n {
                return Err(domain_error(
                    DOMAIN_VARIATIONAL,
                    DomainErrorCode::InvalidTopology,
                    format!(
                        "ComplexHarmonicSweep C dimension mismatch: {}x{}, expected {}x{}",
                        c.nrows(),
                        c.ncols(),
                        n,
                        n
                    ),
                ));
            }
        }

        let lu = FaerLuSolver::new(config.to_lu_config())?;
        let versions = VersionChain::new();
        if n == 0 {
            return Ok(Self {
                dim: 0,
                has_imag: false,
                lu,
                symbolic: None,
                single_col_ptrs: vec![0],
                single_row_indices: Vec::new(),
                k_aligned: Vec::new(),
                m_aligned: Vec::new(),
                c_aligned: Vec::new(),
                block_col_ptrs: vec![0],
                block_row_indices: Vec::new(),
                block_map: Vec::new(),
                versions,
            });
        }

        let k_gen = k.expand_to_general()?;
        let m_gen = m.expand_to_general()?;
        let c_gen = match c_explicit {
            Some(c) => Some(c.expand_to_general()?),
            None => None,
        };
        let has_imag = has_damping_hint
            || c_gen
                .as_ref()
                .is_some_and(|cg| cg.values().iter().any(|&v| v != 0.0));

        // Build unified (n x n) CSC sparsity pattern for K, M, C.
        let mut single_col_ptrs = Vec::with_capacity(n + 1);
        single_col_ptrs.push(0usize);
        let mut single_row_indices = Vec::new();
        let mut k_aligned = Vec::new();
        let mut m_aligned = Vec::new();
        let mut c_aligned = Vec::new();

        for col in 0..n {
            let mut rows = BTreeSet::new();
            for &r in &k_gen.row_indices()[k_gen.col_ptrs()[col]..k_gen.col_ptrs()[col + 1]] {
                rows.insert(r);
            }
            for &r in &m_gen.row_indices()[m_gen.col_ptrs()[col]..m_gen.col_ptrs()[col + 1]] {
                rows.insert(r);
            }
            if let Some(ref cg) = c_gen {
                for &r in &cg.row_indices()[cg.col_ptrs()[col]..cg.col_ptrs()[col + 1]] {
                    rows.insert(r);
                }
            }

            let mut k_it = k_gen.col_ptrs()[col]..k_gen.col_ptrs()[col + 1];
            let mut m_it = m_gen.col_ptrs()[col]..m_gen.col_ptrs()[col + 1];
            let mut c_it = c_gen
                .as_ref()
                .map(|cg| cg.col_ptrs()[col]..cg.col_ptrs()[col + 1]);

            let mut k_cur = k_it.next();
            let mut m_cur = m_it.next();
            let mut c_cur = c_it.as_mut().and_then(|it| it.next());

            for r in rows {
                single_row_indices.push(r);
                let kv = if let Some(idx) = k_cur {
                    if k_gen.row_indices()[idx] == r {
                        k_cur = k_it.next();
                        k_gen.values()[idx]
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let mv = if let Some(idx) = m_cur {
                    if m_gen.row_indices()[idx] == r {
                        m_cur = m_it.next();
                        m_gen.values()[idx]
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                let cv = if let (Some(cg), Some(idx)) = (&c_gen, c_cur) {
                    if cg.row_indices()[idx] == r {
                        c_cur = c_it.as_mut().and_then(|it| it.next());
                        cg.values()[idx]
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                k_aligned.push(kv);
                m_aligned.push(mv);
                c_aligned.push(cv);
            }
            single_col_ptrs.push(single_row_indices.len());
        }

        let (block_col_ptrs, block_row_indices, block_map, symbolic) = if has_imag {
            let mut b_col_ptrs = Vec::with_capacity(2 * n + 1);
            b_col_ptrs.push(0usize);
            let mut b_rows = Vec::with_capacity(single_row_indices.len() * 4);
            let mut b_map = Vec::with_capacity(single_row_indices.len() * 4);

            // First n columns: [ A ; B ]
            for col in 0..n {
                let start = single_col_ptrs[col];
                let end = single_col_ptrs[col + 1];
                for idx in start..end {
                    b_rows.push(single_row_indices[idx]);
                    b_map.push((idx, 0u8)); // +A
                }
                for idx in start..end {
                    b_rows.push(n + single_row_indices[idx]);
                    b_map.push((idx, 1u8)); // +B
                }
                b_col_ptrs.push(b_rows.len());
            }
            // Last n columns: [ -B ; A ]
            for col in 0..n {
                let start = single_col_ptrs[col];
                let end = single_col_ptrs[col + 1];
                for idx in start..end {
                    b_rows.push(single_row_indices[idx]);
                    b_map.push((idx, 2u8)); // -B
                }
                for idx in start..end {
                    b_rows.push(n + single_row_indices[idx]);
                    b_map.push((idx, 0u8)); // +A
                }
                b_col_ptrs.push(b_rows.len());
            }

            let dummy = CscMatrix::try_new(
                2 * n,
                2 * n,
                MatrixStorage::General,
                DeviceKind::Cpu,
                b_col_ptrs.clone(),
                b_rows.clone(),
                vec![0.0; b_rows.len()],
            )?;
            let sym = lu.analyze_typed(&dummy.pattern(), versions.pattern)?;
            (b_col_ptrs, b_rows, b_map, Some(sym))
        } else {
            let dummy = CscMatrix::try_new(
                n,
                n,
                MatrixStorage::General,
                DeviceKind::Cpu,
                single_col_ptrs.clone(),
                single_row_indices.clone(),
                vec![0.0; single_row_indices.len()],
            )?;
            let sym = lu.analyze_typed(&dummy.pattern(), versions.pattern)?;
            (vec![0], Vec::new(), Vec::new(), Some(sym))
        };

        Ok(Self {
            dim: n,
            has_imag,
            lu,
            symbolic,
            single_col_ptrs,
            single_row_indices,
            k_aligned,
            m_aligned,
            c_aligned,
            block_col_ptrs,
            block_row_indices,
            block_map,
            versions,
        })
    }

    /// Solves `[(1 + i g) K + i ω (α M + β K + C) - ω^2 M] u = f_re + i f_im` at angular
    /// frequency `omega` (rad/s), reusing the precomputed symbolic factorization.
    #[allow(clippy::too_many_arguments)]
    pub fn solve_at_omega(
        &mut self,
        omega: f64,
        structural_g: f64,
        rayleigh_alpha: f64,
        rayleigh_beta: f64,
        f_re: &[f64],
        f_im: &[f64],
    ) -> KernelResult<ComplexSolveOutput> {
        let n = self.dim;
        if f_re.len() != n || f_im.len() != n {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::InvalidTopology,
                format!(
                    "ComplexHarmonicSweep RHS mismatch: dim={n}, f_re={}, f_im={}",
                    f_re.len(),
                    f_im.len()
                ),
            ));
        }
        if !omega.is_finite()
            || !structural_g.is_finite()
            || !rayleigh_alpha.is_finite()
            || !rayleigh_beta.is_finite()
            || f_re.iter().chain(f_im.iter()).any(|v| !v.is_finite())
        {
            return Err(domain_error(
                DOMAIN_VARIATIONAL,
                DomainErrorCode::NonFiniteValue,
                "Non-finite input to ComplexHarmonicSweep::solve_at_omega",
            ));
        }
        if n == 0 {
            return Ok(ComplexSolveOutput {
                u_re: Vec::new(),
                u_im: Vec::new(),
                backward_error: 0.0,
                residual_inf: 0.0,
                dim: 0,
            });
        }

        let omega2 = omega * omega;
        let nnz = self.single_row_indices.len();
        let mut a_vals = Vec::with_capacity(nnz);
        let mut b_vals = Vec::with_capacity(nnz);
        for idx in 0..nnz {
            let k = self.k_aligned[idx];
            let m = self.m_aligned[idx];
            let c = self.c_aligned[idx];
            a_vals.push(k - omega2 * m);
            b_vals.push(
                structural_g * k + omega * (rayleigh_alpha * m + rayleigh_beta * k + c),
            );
        }

        self.versions = self.versions.bump_numeric();
        let num_ver = self.versions.numeric;
        let sym = self
            .symbolic
            .as_ref()
            .expect("non-empty sweep always has symbolic factor");

        let (u_re, u_im) = if self.has_imag {
            let mut block_vals = Vec::with_capacity(self.block_map.len());
            for &(s_idx, role) in &self.block_map {
                let v = match role {
                    0 => a_vals[s_idx],
                    1 => b_vals[s_idx],
                    _ => -b_vals[s_idx],
                };
                block_vals.push(v);
            }
            let block_csc = CscMatrix::try_new(
                2 * n,
                2 * n,
                MatrixStorage::General,
                DeviceKind::Cpu,
                self.block_col_ptrs.clone(),
                self.block_row_indices.clone(),
                block_vals,
            )?;
            let fac = self.lu.factorize_typed(sym, &block_csc, num_ver)?;
            let mut rhs = Vec::with_capacity(2 * n);
            rhs.extend_from_slice(f_re);
            rhs.extend_from_slice(f_im);
            let mut sol = vec![0.0_f64; 2 * n];
            fac.solve(&rhs, &mut sol)?;
            (sol[..n].to_vec(), sol[n..].to_vec())
        } else {
            let a_csc = CscMatrix::try_new(
                n,
                n,
                MatrixStorage::General,
                DeviceKind::Cpu,
                self.single_col_ptrs.clone(),
                self.single_row_indices.clone(),
                a_vals.clone(),
            )?;
            let fac = self.lu.factorize_typed(sym, &a_csc, num_ver)?;
            let mut ur = vec![0.0_f64; n];
            let mut ui = vec![0.0_f64; n];
            fac.solve(f_re, &mut ur)?;
            fac.solve(f_im, &mut ui)?;
            (ur, ui)
        };

        let (residual_inf, backward_error) = complex_backward_error_aligned(
            n,
            &self.single_col_ptrs,
            &self.single_row_indices,
            &a_vals,
            &b_vals,
            &u_re,
            &u_im,
            f_re,
            f_im,
        );

        Ok(ComplexSolveOutput {
            u_re,
            u_im,
            backward_error,
            residual_inf,
            dim: n,
        })
    }
}

fn build_block_2x2_csc(a: &CscMatrix, b: &CscMatrix) -> KernelResult<CscMatrix> {
    let n = a.nrows();
    let mut triplets = Vec::with_capacity((a.nnz() + b.nnz()) * 2);
    for col in 0..n {
        for idx in a.col_ptrs()[col]..a.col_ptrs()[col + 1] {
            let r = a.row_indices()[idx];
            let v = a.values()[idx];
            if v != 0.0 {
                triplets.push((r, col, v));
                triplets.push((n + r, n + col, v));
            }
        }
        for idx in b.col_ptrs()[col]..b.col_ptrs()[col + 1] {
            let r = b.row_indices()[idx];
            let v = b.values()[idx];
            if v != 0.0 {
                triplets.push((n + r, col, v));
                triplets.push((r, n + col, -v));
            }
        }
    }
    CscMatrix::from_triplets(2 * n, 2 * n, MatrixStorage::General, &triplets)
}

/// Computes `(||Z u - F||_inf, ||Z u - F||_inf / (||Z||_inf ||u||_inf + ||F||_inf))`
/// for `Z = A + i B` in `General` CSC storage.
pub fn complex_backward_error(
    a_gen: &CscMatrix,
    b_gen: &CscMatrix,
    u_re: &[f64],
    u_im: &[f64],
    f_re: &[f64],
    f_im: &[f64],
) -> KernelResult<(f64, f64)> {
    let n = a_gen.nrows();
    let mut r_re = vec![0.0_f64; n];
    let mut r_im = vec![0.0_f64; n];
    let mut row_z_sum = vec![0.0_f64; n];

    // Accumulate Z u = (A u_r - B u_i) + i (B u_r + A u_i) and complex row-sum ||Z||_inf.
    // Merge A and B per column to get exact |A_ij + i B_ij| = hypot(A_ij, B_ij).
    for col in 0..n {
        let mut a_it = a_gen.col_ptrs()[col]..a_gen.col_ptrs()[col + 1];
        let mut b_it = b_gen.col_ptrs()[col]..b_gen.col_ptrs()[col + 1];
        let mut a_cur = a_it.next();
        let mut b_cur = b_it.next();
        let ur = u_re[col];
        let ui = u_im[col];

        while a_cur.is_some() || b_cur.is_some() {
            let (row, av, bv) = match (a_cur, b_cur) {
                (Some(ai), Some(bi)) => {
                    let ar = a_gen.row_indices()[ai];
                    let br = b_gen.row_indices()[bi];
                    if ar < br {
                        a_cur = a_it.next();
                        (ar, a_gen.values()[ai], 0.0)
                    } else if br < ar {
                        b_cur = b_it.next();
                        (br, 0.0, b_gen.values()[bi])
                    } else {
                        a_cur = a_it.next();
                        b_cur = b_it.next();
                        (ar, a_gen.values()[ai], b_gen.values()[bi])
                    }
                }
                (Some(ai), None) => {
                    a_cur = a_it.next();
                    (a_gen.row_indices()[ai], a_gen.values()[ai], 0.0)
                }
                (None, Some(bi)) => {
                    b_cur = b_it.next();
                    (b_gen.row_indices()[bi], 0.0, b_gen.values()[bi])
                }
                (None, None) => unreachable!(),
            };
            r_re[row] += av * ur - bv * ui;
            r_im[row] += bv * ur + av * ui;
            row_z_sum[row] += av.hypot(bv);
        }
    }

    let mut res_inf = 0.0_f64;
    let mut u_inf = 0.0_f64;
    let mut f_inf = 0.0_f64;
    let mut z_inf = 0.0_f64;
    for i in 0..n {
        let dr = r_re[i] - f_re[i];
        let di = r_im[i] - f_im[i];
        res_inf = res_inf.max(dr.hypot(di));
        u_inf = u_inf.max(u_re[i].hypot(u_im[i]));
        f_inf = f_inf.max(f_re[i].hypot(f_im[i]));
        z_inf = z_inf.max(row_z_sum[i]);
    }
    let denom = z_inf * u_inf + f_inf;
    let berr = if denom == 0.0 {
        if res_inf == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        res_inf / denom
    };
    Ok((res_inf, berr))
}

#[allow(clippy::too_many_arguments)]
fn complex_backward_error_aligned(
    n: usize,
    col_ptrs: &[usize],
    row_indices: &[usize],
    a_vals: &[f64],
    b_vals: &[f64],
    u_re: &[f64],
    u_im: &[f64],
    f_re: &[f64],
    f_im: &[f64],
) -> (f64, f64) {
    let mut r_re = vec![0.0_f64; n];
    let mut r_im = vec![0.0_f64; n];
    let mut row_z_sum = vec![0.0_f64; n];

    for col in 0..n {
        let ur = u_re[col];
        let ui = u_im[col];
        for idx in col_ptrs[col]..col_ptrs[col + 1] {
            let row = row_indices[idx];
            let av = a_vals[idx];
            let bv = b_vals[idx];
            r_re[row] += av * ur - bv * ui;
            r_im[row] += bv * ur + av * ui;
            row_z_sum[row] += av.hypot(bv);
        }
    }

    let mut res_inf = 0.0_f64;
    let mut u_inf = 0.0_f64;
    let mut f_inf = 0.0_f64;
    let mut z_inf = 0.0_f64;
    for i in 0..n {
        let dr = r_re[i] - f_re[i];
        let di = r_im[i] - f_im[i];
        res_inf = res_inf.max(dr.hypot(di));
        u_inf = u_inf.max(u_re[i].hypot(u_im[i]));
        f_inf = f_inf.max(f_re[i].hypot(f_im[i]));
        z_inf = z_inf.max(row_z_sum[i]);
    }
    let denom = z_inf * u_inf + f_inf;
    let berr = if denom == 0.0 {
        if res_inf == 0.0 {
            0.0
        } else {
            f64::INFINITY
        }
    } else {
        res_inf / denom
    };
    (res_inf, berr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complex_direct_solver_sdof_and_harmonic_sweep_exact() {
        // SDOF: k = 1000, m = 2.5, g = 0.04, zeta = 0.05 (c = 2*zeta*sqrt(k*m) = 5.0)
        // F = 12.0 + 5.0 i
        let k_val = 1000.0_f64;
        let m_val = 2.5_f64;
        let g = 0.04_f64;
        let c_val = 2.0 * 0.05 * (k_val * m_val).sqrt();
        let f_re = [12.0_f64];
        let f_im = [5.0_f64];

        let k = CscMatrix::from_triplets(1, 1, MatrixStorage::SymmetricLower, &[(0, 0, k_val)])
            .unwrap();
        let m = CscMatrix::from_triplets(1, 1, MatrixStorage::SymmetricLower, &[(0, 0, m_val)])
            .unwrap();
        let c = CscMatrix::from_triplets(1, 1, MatrixStorage::SymmetricLower, &[(0, 0, c_val)])
            .unwrap();

        let mut sweep =
            ComplexHarmonicSweep::new(&k, &m, Some(&c), true, ComplexSolverConfig::default())
                .unwrap();

        for &omega in &[0.0_f64, 10.0, (k_val / m_val).sqrt(), 35.0] {
            let out = sweep
                .solve_at_omega(omega, g, 0.0, 0.0, &f_re, &f_im)
                .unwrap();
            let zr = k_val - omega * omega * m_val;
            let zi = g * k_val + omega * c_val;
            let denom = zr * zr + zi * zi;
            let u_re_exact = (f_re[0] * zr + f_im[0] * zi) / denom;
            let u_im_exact = (f_im[0] * zr - f_re[0] * zi) / denom;

            assert!((out.u_re[0] - u_re_exact).abs() < 1e-14);
            assert!((out.u_im[0] - u_im_exact).abs() < 1e-14);
            assert!(out.backward_error < 1e-14, "berr={}", out.backward_error);
        }

        // Multi-DOF complex direct solve check with non-trivial complex coupling.
        let a = CscMatrix::from_triplets(
            3,
            3,
            MatrixStorage::SymmetricLower,
            &[
                (0, 0, 20.0),
                (1, 0, -10.0),
                (1, 1, 30.0),
                (2, 1, -15.0),
                (2, 2, 25.0),
            ],
        )
        .unwrap();
        let b = CscMatrix::from_triplets(
            3,
            3,
            MatrixStorage::SymmetricLower,
            &[
                (0, 0, 2.0),
                (1, 0, -0.5),
                (1, 1, 3.0),
                (2, 1, -0.8),
                (2, 2, 1.5),
            ],
        )
        .unwrap();
        let solver = ComplexDirectSolver::new();
        let out = solver
            .solve_complex(&a, &b, &[1.0, -2.0, 3.5], &[0.5, 4.0, -1.2])
            .unwrap();
        assert!(
            out.backward_error < 1e-14,
            "3-DOF complex backward error = {}",
            out.backward_error
        );
    }
}
