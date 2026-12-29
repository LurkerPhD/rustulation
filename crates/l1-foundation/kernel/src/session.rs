//! Execution budgets, cooperative cancellation tokens, thread budgeting,
//! and minimal snapshot identifiers.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};

/// Identifier for a snapshot node in a session snapshot tree (full tree in M4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct SnapshotId(pub u64);

/// Snapshot retention rule (full eviction engine in M4).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RetentionPolicy {
    KeepAll,
    KeepLast(usize),
    Pinned,
}

/// Cooperative execution budget limits checked at operator, iteration, and batch boundaries.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budget {
    pub max_wall_ms: Option<u64>,
    pub max_memory_mb: Option<u64>,
    pub max_iters: Option<usize>,
    pub max_cutbacks: Option<usize>,
    pub divergence_streak_limit: Option<usize>,
    pub max_threads: usize,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            max_wall_ms: None,
            max_memory_mb: None,
            max_iters: None,
            max_cutbacks: None,
            divergence_streak_limit: None,
            max_threads: 1,
        }
    }
}

impl Budget {
    pub fn check_iter(&self, iter: usize) -> KernelResult<()> {
        if let Some(limit) = self.max_iters {
            if iter > limit {
                return Err(DiagnosticError::new(
                    ErrorDomain::BUDGET,
                    ErrorCode::BUDGET_EXHAUSTED,
                    format!("Iteration count {} exceeded max_iters {}", iter, limit),
                )
                .with_context_usize("iter", iter)
                .with_context_usize("max_iters", limit));
            }
        }
        Ok(())
    }

    pub fn check_cutbacks(&self, cutbacks: usize) -> KernelResult<()> {
        if let Some(limit) = self.max_cutbacks {
            if cutbacks > limit {
                return Err(DiagnosticError::new(
                    ErrorDomain::BUDGET,
                    ErrorCode::BUDGET_EXHAUSTED,
                    format!("Cutback count {} exceeded max_cutbacks {}", cutbacks, limit),
                )
                .with_context_usize("cutbacks", cutbacks)
                .with_context_usize("max_cutbacks", limit));
            }
        }
        Ok(())
    }

    pub fn check_divergence_streak(&self, streak: usize) -> KernelResult<()> {
        if let Some(limit) = self.divergence_streak_limit {
            if streak >= limit {
                return Err(DiagnosticError::new(
                    ErrorDomain::BUDGET,
                    ErrorCode::BUDGET_EXHAUSTED,
                    format!(
                        "Divergence streak {} reached divergence_streak_limit {}",
                        streak, limit
                    ),
                )
                .with_context_usize("streak", streak)
                .with_context_usize("divergence_streak_limit", limit));
            }
        }
        Ok(())
    }

    pub fn check_memory_mb(&self, used_mb: u64) -> KernelResult<()> {
        if let Some(limit) = self.max_memory_mb {
            if used_mb > limit {
                return Err(DiagnosticError::new(
                    ErrorDomain::BUDGET,
                    ErrorCode::BUDGET_EXHAUSTED,
                    format!("Memory usage {} MB exceeded max_memory_mb {}", used_mb, limit),
                )
                .with_context_u64("used_mb", used_mb)
                .with_context_u64("max_memory_mb", limit));
            }
        }
        Ok(())
    }

    pub fn check_wall_ms(&self, elapsed_ms: u64) -> KernelResult<()> {
        if let Some(limit) = self.max_wall_ms {
            if elapsed_ms > limit {
                return Err(DiagnosticError::new(
                    ErrorDomain::BUDGET,
                    ErrorCode::BUDGET_EXHAUSTED,
                    format!("Elapsed wall time {} ms exceeded max_wall_ms {}", elapsed_ms, limit),
                )
                .with_context_u64("elapsed_ms", elapsed_ms)
                .with_context_u64("max_wall_ms", limit));
            }
        }
        Ok(())
    }
}

/// Thread-safe cooperative cancellation token checked at operator/iteration boundaries.
#[derive(Debug, Clone)]
pub struct CancellationToken {
    cancelled: Arc<AtomicBool>,
    deadline: Option<Instant>,
}

impl Default for CancellationToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancellationToken {
    pub fn new() -> Self {
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            deadline: None,
        }
    }

    pub fn with_budget(budget: &Budget) -> Self {
        let deadline = budget
            .max_wall_ms
            .map(|ms| Instant::now() + Duration::from_millis(ms));
        Self {
            cancelled: Arc::new(AtomicBool::new(false)),
            deadline,
        }
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn is_cancelled(&self) -> bool {
        if self.cancelled.load(Ordering::Acquire) {
            return true;
        }
        if let Some(dl) = self.deadline {
            if Instant::now() >= dl {
                return true;
            }
        }
        false
    }

    pub fn check(&self) -> KernelResult<()> {
        if self.cancelled.load(Ordering::Acquire) {
            return Err(DiagnosticError::new(
                ErrorDomain::BUDGET,
                ErrorCode::BUDGET_EXHAUSTED,
                "Execution cancelled cooperatively via CancellationToken",
            ));
        }
        if let Some(dl) = self.deadline {
            if Instant::now() >= dl {
                return Err(DiagnosticError::new(
                    ErrorDomain::BUDGET,
                    ErrorCode::BUDGET_EXHAUSTED,
                    "Execution exceeded cooperative wall-clock deadline",
                ));
            }
        }
        Ok(())
    }
}

/// Computed thread allocation across concurrent branches.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThreadBudgetPlan {
    pub total_threads: usize,
    pub requested_branches: usize,
    pub active_branches: usize,
    pub threads_per_branch: usize,
    pub queued_branches: usize,
}

/// Computes active branch concurrency and per-branch thread allocation.
///
/// Requires `total_threads >= 1`. Empty batches (`branches == 0`) return immediately with
/// zero active branches. For `branches > 0`:
/// - `active_branches = min(branches, total_threads)`
/// - `threads_per_branch = max(1, total_threads / active_branches)`
/// - `queued_branches = branches - active_branches`
pub fn compute_thread_budget(
    total_threads: usize,
    branches: usize,
) -> KernelResult<ThreadBudgetPlan> {
    if total_threads == 0 {
        return Err(DiagnosticError::new(
            ErrorDomain::BUDGET,
            ErrorCode::INVALID_ARGUMENT,
            "Effective thread budget N must be >= 1",
        ));
    }
    if branches == 0 {
        return Ok(ThreadBudgetPlan {
            total_threads,
            requested_branches: 0,
            active_branches: 0,
            threads_per_branch: 0,
            queued_branches: 0,
        });
    }
    let active_branches = branches.min(total_threads);
    let threads_per_branch = (total_threads / active_branches).max(1);
    let queued_branches = branches - active_branches;
    Ok(ThreadBudgetPlan {
        total_threads,
        requested_branches: branches,
        active_branches,
        threads_per_branch,
        queued_branches,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_budget_8_cores_16_branches_is_8_by_1() {
        let plan = compute_thread_budget(8, 16).unwrap();
        assert_eq!(plan.active_branches, 8);
        assert_eq!(plan.threads_per_branch, 1);
        assert_eq!(plan.queued_branches, 8);
        assert!(plan.active_branches * plan.threads_per_branch <= 8);

        let plan2 = compute_thread_budget(8, 3).unwrap();
        assert_eq!(plan2.active_branches, 3);
        assert_eq!(plan2.threads_per_branch, 2);
        assert_eq!(plan2.queued_branches, 0);

        let empty = compute_thread_budget(8, 0).unwrap();
        assert_eq!(empty.active_branches, 0);
        assert_eq!(empty.threads_per_branch, 0);

        assert!(compute_thread_budget(0, 4).is_err());
    }

    #[test]
    fn cooperative_cancellation_and_budget_checks() {
        let token = CancellationToken::new();
        assert!(token.check().is_ok());
        token.cancel();
        assert_eq!(
            token.check().unwrap_err().code.as_str(),
            ErrorCode::BUDGET_EXHAUSTED
        );

        let budget = Budget {
            max_iters: Some(10),
            max_cutbacks: Some(3),
            divergence_streak_limit: Some(2),
            ..Default::default()
        };
        assert!(budget.check_iter(10).is_ok());
        assert_eq!(
            budget.check_iter(11).unwrap_err().code.as_str(),
            ErrorCode::BUDGET_EXHAUSTED
        );
        assert!(budget.check_cutbacks(3).is_ok());
        assert!(budget.check_cutbacks(4).is_err());
        assert!(budget.check_divergence_streak(1).is_ok());
        assert!(budget.check_divergence_streak(2).is_err());
    }
}
