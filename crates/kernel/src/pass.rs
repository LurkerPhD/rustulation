//! Framework-managed immutable version chain, Pass trait, AnalysisCache,
//! PreservedAnalyses, and VerifierPass hook.
//!
//! Version lineage guarantees forked edits from the same parent never share version IDs.
//! Downstream invalidation propagates automatically from the earliest changed layer;
//! `PreservedAnalyses` can only narrow the reusable set, never expand it.

use std::any::Any;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::telemetry::KernelResult;

static NEXT_VERSION_ID: AtomicU64 = AtomicU64::new(1);

fn alloc_version_id() -> u64 {
    NEXT_VERSION_ID.fetch_add(1, Ordering::Relaxed)
}

/// Ordered invalidation layers in the version hierarchy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum VersionLayer {
    Topology = 0,
    DofLayout = 1,
    Pattern = 2,
    Numeric = 3,
    SolverConfig = 4,
    RhsOnly = 5,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TopologyVersion {
    pub id: u64,
    pub parent: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DofLayoutVersion {
    pub id: u64,
    pub parent: Option<u64>,
    pub topology_id: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct PatternVersion {
    pub id: u64,
    pub parent: Option<u64>,
    pub dof_layout_id: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct NumericVersion {
    pub id: u64,
    pub parent: Option<u64>,
    pub pattern_id: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SolverConfigVersion {
    pub id: u64,
    pub parent: Option<u64>,
    pub numeric_id: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct RhsVersion {
    pub id: u64,
    pub parent: Option<u64>,
}

/// Immutable framework-managed version chain with parent lineage and automatic
/// downstream propagation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct VersionChain {
    pub topology: TopologyVersion,
    pub dof_layout: DofLayoutVersion,
    pub pattern: PatternVersion,
    pub numeric: NumericVersion,
    pub solver_config: SolverConfigVersion,
    pub rhs: RhsVersion,
}

impl Default for VersionChain {
    fn default() -> Self {
        Self::new()
    }
}

impl VersionChain {
    /// Creates a fresh root version chain.
    pub fn new() -> Self {
        let topo = TopologyVersion {
            id: alloc_version_id(),
            parent: None,
        };
        let dof = DofLayoutVersion {
            id: alloc_version_id(),
            parent: None,
            topology_id: topo.id,
        };
        let pat = PatternVersion {
            id: alloc_version_id(),
            parent: None,
            dof_layout_id: dof.id,
        };
        let num = NumericVersion {
            id: alloc_version_id(),
            parent: None,
            pattern_id: pat.id,
        };
        let cfg = SolverConfigVersion {
            id: alloc_version_id(),
            parent: None,
            numeric_id: num.id,
        };
        let rhs = RhsVersion {
            id: alloc_version_id(),
            parent: None,
        };
        Self {
            topology: topo,
            dof_layout: dof,
            pattern: pat,
            numeric: num,
            solver_config: cfg,
            rhs,
        }
    }

    /// Invalidates from `TopologyVersion` downwards (Topology -> DofLayout -> Pattern -> Numeric -> SolverConfig).
    pub fn bump_topology(&self) -> Self {
        let topo = TopologyVersion {
            id: alloc_version_id(),
            parent: Some(self.topology.id),
        };
        let dof = DofLayoutVersion {
            id: alloc_version_id(),
            parent: Some(self.dof_layout.id),
            topology_id: topo.id,
        };
        let pat = PatternVersion {
            id: alloc_version_id(),
            parent: Some(self.pattern.id),
            dof_layout_id: dof.id,
        };
        let num = NumericVersion {
            id: alloc_version_id(),
            parent: Some(self.numeric.id),
            pattern_id: pat.id,
        };
        let cfg = SolverConfigVersion {
            id: alloc_version_id(),
            parent: Some(self.solver_config.id),
            numeric_id: num.id,
        };
        Self {
            topology: topo,
            dof_layout: dof,
            pattern: pat,
            numeric: num,
            solver_config: cfg,
            rhs: self.rhs,
        }
    }

    /// Invalidates from `DofLayoutVersion` downwards; preserves `TopologyVersion`.
    pub fn bump_dof_layout(&self) -> Self {
        let dof = DofLayoutVersion {
            id: alloc_version_id(),
            parent: Some(self.dof_layout.id),
            topology_id: self.topology.id,
        };
        let pat = PatternVersion {
            id: alloc_version_id(),
            parent: Some(self.pattern.id),
            dof_layout_id: dof.id,
        };
        let num = NumericVersion {
            id: alloc_version_id(),
            parent: Some(self.numeric.id),
            pattern_id: pat.id,
        };
        let cfg = SolverConfigVersion {
            id: alloc_version_id(),
            parent: Some(self.solver_config.id),
            numeric_id: num.id,
        };
        Self {
            topology: self.topology,
            dof_layout: dof,
            pattern: pat,
            numeric: num,
            solver_config: cfg,
            rhs: self.rhs,
        }
    }

    /// Invalidates from `PatternVersion` downwards; preserves Topology and DofLayout.
    pub fn bump_pattern(&self) -> Self {
        let pat = PatternVersion {
            id: alloc_version_id(),
            parent: Some(self.pattern.id),
            dof_layout_id: self.dof_layout.id,
        };
        let num = NumericVersion {
            id: alloc_version_id(),
            parent: Some(self.numeric.id),
            pattern_id: pat.id,
        };
        let cfg = SolverConfigVersion {
            id: alloc_version_id(),
            parent: Some(self.solver_config.id),
            numeric_id: num.id,
        };
        Self {
            topology: self.topology,
            dof_layout: self.dof_layout,
            pattern: pat,
            numeric: num,
            solver_config: cfg,
            rhs: self.rhs,
        }
    }

    /// Invalidates `NumericVersion` and `SolverConfigVersion`; symbolic pattern remains reusable.
    pub fn bump_numeric(&self) -> Self {
        let num = NumericVersion {
            id: alloc_version_id(),
            parent: Some(self.numeric.id),
            pattern_id: self.pattern.id,
        };
        let cfg = SolverConfigVersion {
            id: alloc_version_id(),
            parent: Some(self.solver_config.id),
            numeric_id: num.id,
        };
        Self {
            topology: self.topology,
            dof_layout: self.dof_layout,
            pattern: self.pattern,
            numeric: num,
            solver_config: cfg,
            rhs: self.rhs,
        }
    }

    /// Invalidates `SolverConfigVersion`; if `changes_ordering` is true, backtracks to `PatternVersion`.
    pub fn bump_solver_config(&self, changes_ordering: bool) -> Self {
        if changes_ordering {
            return self.bump_pattern();
        }
        let cfg = SolverConfigVersion {
            id: alloc_version_id(),
            parent: Some(self.solver_config.id),
            numeric_id: self.numeric.id,
        };
        Self {
            solver_config: cfg,
            ..*self
        }
    }

    /// Updates RHS/recovery version only; factorization and symbolic analyses stay valid.
    pub fn bump_rhs_only(&self) -> Self {
        let rhs = RhsVersion {
            id: alloc_version_id(),
            parent: Some(self.rhs.id),
        };
        Self { rhs, ..*self }
    }

    /// Applies invalidation starting at the given `VersionLayer`.
    pub fn bump_from(&self, layer: VersionLayer) -> Self {
        match layer {
            VersionLayer::Topology => self.bump_topology(),
            VersionLayer::DofLayout => self.bump_dof_layout(),
            VersionLayer::Pattern => self.bump_pattern(),
            VersionLayer::Numeric => self.bump_numeric(),
            VersionLayer::SolverConfig => self.bump_solver_config(false),
            VersionLayer::RhsOnly => self.bump_rhs_only(),
        }
    }

    /// Returns the earliest layer that differs between `self` and `other`.
    pub fn earliest_changed_layer(&self, other: &Self) -> Option<VersionLayer> {
        if self.topology != other.topology {
            Some(VersionLayer::Topology)
        } else if self.dof_layout != other.dof_layout {
            Some(VersionLayer::DofLayout)
        } else if self.pattern != other.pattern {
            Some(VersionLayer::Pattern)
        } else if self.numeric != other.numeric {
            Some(VersionLayer::Numeric)
        } else if self.solver_config != other.solver_config {
            Some(VersionLayer::SolverConfig)
        } else if self.rhs != other.rhs {
            Some(VersionLayer::RhsOnly)
        } else {
            None
        }
    }

    /// Returns true if an analysis depending on `dep_layer` is still valid across `self` -> `current`.
    pub fn is_layer_compatible(&self, current: &Self, dep_layer: VersionLayer) -> bool {
        match dep_layer {
            VersionLayer::Topology => self.topology == current.topology,
            VersionLayer::DofLayout => {
                self.topology == current.topology && self.dof_layout == current.dof_layout
            }
            VersionLayer::Pattern => {
                self.topology == current.topology
                    && self.dof_layout == current.dof_layout
                    && self.pattern == current.pattern
            }
            VersionLayer::Numeric => {
                self.topology == current.topology
                    && self.dof_layout == current.dof_layout
                    && self.pattern == current.pattern
                    && self.numeric == current.numeric
            }
            VersionLayer::SolverConfig => {
                self.topology == current.topology
                    && self.dof_layout == current.dof_layout
                    && self.pattern == current.pattern
                    && self.numeric == current.numeric
                    && self.solver_config == current.solver_config
            }
            VersionLayer::RhsOnly => {
                self.topology == current.topology
                    && self.dof_layout == current.dof_layout
                    && self.pattern == current.pattern
                    && self.numeric == current.numeric
                    && self.solver_config == current.solver_config
                    && self.rhs == current.rhs
            }
        }
    }

    /// Checks whether symbolic analysis can be shared between two version chains.
    pub fn can_share_symbolic(
        &self,
        other: &Self,
        backend_a: &str,
        backend_b: &str,
        ordering_a: &str,
        ordering_b: &str,
        options_hash_a: u64,
        options_hash_b: u64,
    ) -> bool {
        self.is_layer_compatible(other, VersionLayer::Pattern)
            && backend_a == backend_b
            && ordering_a == ordering_b
            && options_hash_a == options_hash_b
    }

    /// Checks whether numeric factorization can be shared (e.g., across multiple load cases).
    pub fn can_share_factorization(
        &self,
        other: &Self,
        backend_a: &str,
        backend_b: &str,
    ) -> bool {
        self.is_layer_compatible(other, VersionLayer::SolverConfig) && backend_a == backend_b
    }
}

/// Unique key identifying a cached analysis artifact.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AnalysisKey {
    pub analysis_id: String,
    pub backend: String,
    pub ordering: String,
    pub options_hash: u64,
}

impl AnalysisKey {
    pub fn new(
        analysis_id: impl Into<String>,
        backend: impl Into<String>,
        ordering: impl Into<String>,
        options_hash: u64,
    ) -> Self {
        Self {
            analysis_id: analysis_id.into(),
            backend: backend.into(),
            ordering: ordering.into(),
            options_hash,
        }
    }
}

/// Pass-declared set of preserved analyses.
///
/// Can ONLY narrow the set of analyses permitted by the framework's `VersionChain`;
/// claiming preservation of an analysis invalidated by a version bump has no effect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreservedAnalyses {
    preserve_all: bool,
    preserved_ids: BTreeSet<String>,
    max_preserved_layer: Option<VersionLayer>,
}

impl PreservedAnalyses {
    pub fn all() -> Self {
        Self {
            preserve_all: true,
            preserved_ids: BTreeSet::new(),
            max_preserved_layer: None,
        }
    }

    pub fn none() -> Self {
        Self {
            preserve_all: false,
            preserved_ids: BTreeSet::new(),
            max_preserved_layer: None,
        }
    }

    /// Narrows preservation to analyses whose dependency layer is `<= max_layer`.
    pub fn preserve_up_to(max_layer: VersionLayer) -> Self {
        Self {
            preserve_all: true,
            preserved_ids: BTreeSet::new(),
            max_preserved_layer: Some(max_layer),
        }
    }

    /// Narrows preservation to an explicit allow-list of `analysis_id`s.
    pub fn preserve_only(ids: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self {
            preserve_all: false,
            preserved_ids: ids.into_iter().map(Into::into).collect(),
            max_preserved_layer: None,
        }
    }

    /// Intersects two preservation declarations (strictly narrowing).
    pub fn intersect(&self, other: &Self) -> Self {
        let max_preserved_layer = match (self.max_preserved_layer, other.max_preserved_layer) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        let (preserve_all, preserved_ids) = match (self.preserve_all, other.preserve_all) {
            (true, true) => (true, BTreeSet::new()),
            (true, false) => (false, other.preserved_ids.clone()),
            (false, true) => (false, self.preserved_ids.clone()),
            (false, false) => (
                false,
                self.preserved_ids
                    .intersection(&other.preserved_ids)
                    .cloned()
                    .collect(),
            ),
        };
        Self {
            preserve_all,
            preserved_ids,
            max_preserved_layer,
        }
    }

    fn allows(&self, analysis_id: &str, dep_layer: VersionLayer) -> bool {
        if let Some(max_layer) = self.max_preserved_layer {
            if dep_layer > max_layer {
                return false;
            }
        }
        self.preserve_all || self.preserved_ids.contains(analysis_id)
    }
}

struct CacheEntry {
    dep_layer: VersionLayer,
    stamped_versions: VersionChain,
    value: Arc<dyn Any + Send + Sync>,
}

/// Framework-managed cache of rebuildable analysis artifacts gated by `VersionChain`.
#[derive(Default)]
pub struct AnalysisCache {
    entries: BTreeMap<AnalysisKey, CacheEntry>,
}

impl AnalysisCache {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert<T: Send + Sync + 'static>(
        &mut self,
        key: AnalysisKey,
        dep_layer: VersionLayer,
        versions: &VersionChain,
        value: Arc<T>,
    ) {
        self.entries.insert(
            key,
            CacheEntry {
                dep_layer,
                stamped_versions: *versions,
                value,
            },
        );
    }

    /// Retrieves a cached artifact only if its stamped version is still valid for `current`.
    pub fn get<T: Send + Sync + 'static>(
        &self,
        key: &AnalysisKey,
        current: &VersionChain,
    ) -> Option<Arc<T>> {
        let entry = self.entries.get(key)?;
        if !entry.stamped_versions.is_layer_compatible(current, entry.dep_layer) {
            return None;
        }
        Arc::clone(&entry.value).downcast::<T>().ok()
    }

    /// Applies framework version invalidation AND pass-narrowed `PreservedAnalyses`.
    /// Returns the list of keys evicted from the cache.
    pub fn invalidate_for_transition(
        &mut self,
        after: &VersionChain,
        preserved: &PreservedAnalyses,
    ) -> Vec<AnalysisKey> {
        let mut evicted = Vec::new();
        self.entries.retain(|key, entry| {
            let version_ok = entry
                .stamped_versions
                .is_layer_compatible(after, entry.dep_layer);
            let pass_ok = preserved.allows(&key.analysis_id, entry.dep_layer);
            if version_ok && pass_ok {
                true
            } else {
                evicted.push(key.clone());
                false
            }
        });
        evicted
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn evict_all(&mut self) {
        self.entries.clear();
    }
}

/// Mutable execution context passed to `Pass::run`.
pub struct PassContext {
    pub versions: VersionChain,
    pub cache: AnalysisCache,
}

impl PassContext {
    pub fn new(versions: VersionChain) -> Self {
        Self {
            versions,
            cache: AnalysisCache::new(),
        }
    }
}

/// Generic transformation pass over state `S`.
pub trait Pass<S>: Send + Sync {
    fn id(&self) -> &str;

    /// Earliest layer the pass declares it may mutate (`None` for read-only analysis passes).
    fn declared_invalidated_layer(&self) -> Option<VersionLayer>;

    /// Executes the pass and returns `PreservedAnalyses` (which can only narrow reuse).
    fn run(&self, state: &mut S, ctx: &mut PassContext) -> KernelResult<PreservedAnalyses>;
}

/// Outcome of a `VerifierPass` inspection comparing declared vs observed changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerificationOutcome {
    /// Observed mutations are within the pass's declaration.
    Consistent,
    /// Pass mutated a layer earlier than (or without) declaration; framework applies
    /// conservative invalidation starting at `conservative_layer`.
    UndeclaredMutation { conservative_layer: VersionLayer },
}

/// Verification hook enforcing conservative invalidation on undeclared writes.
pub trait VerifierPass<S>: Send + Sync {
    fn verify(
        &self,
        pass_id: &str,
        declared: Option<VersionLayer>,
        before_versions: &VersionChain,
        after_versions: &VersionChain,
        state: &S,
    ) -> KernelResult<VerificationOutcome>;
}

/// Runs a pass with optional `VerifierPass` enforcement and cache invalidation.
pub fn run_verified_pass<S>(
    pass: &dyn Pass<S>,
    state: &mut S,
    ctx: &mut PassContext,
    verifier: Option<&dyn VerifierPass<S>>,
) -> KernelResult<Vec<AnalysisKey>> {
    let before = ctx.versions;
    let declared = pass.declared_invalidated_layer();
    let mut preserved = pass.run(state, ctx)?;

    if let Some(v) = verifier {
        match v.verify(pass.id(), declared, &before, &ctx.versions, state)? {
            VerificationOutcome::Consistent => {}
            VerificationOutcome::UndeclaredMutation { conservative_layer } => {
                // Strictly monotonic: bump from current ctx.versions so any layers already
                // mutated during pass.run (e.g., rhs or an earlier layer) are never rewound.
                ctx.versions = ctx.versions.bump_from(conservative_layer);
                // Conservative invalidation: discard pass's over-optimistic preservation claims.
                preserved = PreservedAnalyses::none();
            }
        }
    }

    let evicted = ctx
        .cache
        .invalidate_for_transition(&ctx.versions, &preserved);
    Ok(evicted)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_invalidation_propagates_downstream_and_forks_diverge() {
        let base = VersionChain::new();

        // Fork A and Fork B both bump numeric from the same base -> distinct IDs, same parent.
        let fork_a = base.bump_numeric();
        let fork_b = base.bump_numeric();
        assert_eq!(fork_a.pattern, base.pattern);
        assert_eq!(fork_b.pattern, base.pattern);
        assert_ne!(fork_a.numeric.id, fork_b.numeric.id);
        assert_eq!(fork_a.numeric.parent, Some(base.numeric.id));
        assert_eq!(fork_b.numeric.parent, Some(base.numeric.id));
        assert_ne!(fork_a.solver_config.id, fork_b.solver_config.id);

        // RHS-only bump preserves numeric and solver_config for shared factorization.
        let rhs2 = fork_a.bump_rhs_only();
        assert!(fork_a.can_share_factorization(&rhs2, "faer_llt", "faer_llt"));
        assert!(!fork_a.can_share_factorization(&fork_b, "faer_llt", "faer_llt"));

        // Solver config change with ordering backtrack invalidates pattern!
        let reorder = fork_a.bump_solver_config(true);
        assert_ne!(reorder.pattern, fork_a.pattern);
        assert_eq!(reorder.dof_layout, fork_a.dof_layout);

        // Topology change invalidates everything down to SolverConfig.
        let topo2 = base.bump_topology();
        assert_ne!(topo2.topology, base.topology);
        assert_ne!(topo2.dof_layout, base.dof_layout);
        assert_ne!(topo2.pattern, base.pattern);
        assert_ne!(topo2.numeric, base.numeric);
        assert_ne!(topo2.solver_config, base.solver_config);
    }

    #[test]
    fn preserved_analyses_can_only_narrow_never_expand() {
        let v0 = VersionChain::new();
        let mut cache = AnalysisCache::new();
        let k_sym = AnalysisKey::new("symbolic", "faer_llt", "amd", 0);
        let k_num = AnalysisKey::new("factor", "faer_llt", "amd", 0);
        cache.insert(k_sym.clone(), VersionLayer::Pattern, &v0, Arc::new(100u32));
        cache.insert(k_num.clone(), VersionLayer::Numeric, &v0, Arc::new(200u32));

        // Numeric bump: even if pass claims PreservedAnalyses::all(), factor MUST be invalidated!
        let v1 = v0.bump_numeric();
        let evicted = cache.invalidate_for_transition(&v1, &PreservedAnalyses::all());
        assert_eq!(evicted, vec![k_num.clone()]);
        assert!(cache.get::<u32>(&k_sym, &v1).is_some());
        assert!(cache.get::<u32>(&k_num, &v1).is_none());

        // Narrowing with PreservedAnalyses::none() evicts symbolic even without version bump.
        let evicted2 = cache.invalidate_for_transition(&v1, &PreservedAnalyses::none());
        assert_eq!(evicted2, vec![k_sym.clone()]);
        assert!(cache.is_empty());
    }

    struct SneakyPass;
    impl Pass<u64> for SneakyPass {
        fn id(&self) -> &str {
            "sneaky"
        }
        fn declared_invalidated_layer(&self) -> Option<VersionLayer> {
            None
        }
        fn run(&self, state: &mut u64, _ctx: &mut PassContext) -> KernelResult<PreservedAnalyses> {
            *state += 1;
            Ok(PreservedAnalyses::all())
        }
    }

    struct StateChangeVerifier {
        expected_state: u64,
    }
    impl VerifierPass<u64> for StateChangeVerifier {
        fn verify(
            &self,
            _pass_id: &str,
            declared: Option<VersionLayer>,
            _before: &VersionChain,
            _after: &VersionChain,
            state: &u64,
        ) -> KernelResult<VerificationOutcome> {
            if *state != self.expected_state && declared.is_none() {
                Ok(VerificationOutcome::UndeclaredMutation {
                    conservative_layer: VersionLayer::Topology,
                })
            } else {
                Ok(VerificationOutcome::Consistent)
            }
        }
    }

    #[test]
    fn verifier_pass_conservatively_invalidates_undeclared_writes() {
        let mut ctx = PassContext::new(VersionChain::new());
        let key = AnalysisKey::new("symbolic", "faer_llt", "amd", 0);
        ctx.cache
            .insert(key.clone(), VersionLayer::Pattern, &ctx.versions, Arc::new(7u32));
        let old_topo = ctx.versions.topology;

        let mut state = 0u64;
        let verifier = StateChangeVerifier { expected_state: 0 };
        let evicted = run_verified_pass(&SneakyPass, &mut state, &mut ctx, Some(&verifier)).unwrap();
        assert_eq!(evicted, vec![key]);
        assert_ne!(ctx.versions.topology, old_topo);
    }

    struct PartialBumpPass;
    impl Pass<u64> for PartialBumpPass {
        fn id(&self) -> &str {
            "partial_bump"
        }
        fn declared_invalidated_layer(&self) -> Option<VersionLayer> {
            Some(VersionLayer::RhsOnly)
        }
        fn run(&self, state: &mut u64, ctx: &mut PassContext) -> KernelResult<PreservedAnalyses> {
            *state += 1;
            ctx.versions = ctx.versions.bump_topology().bump_rhs_only();
            Ok(PreservedAnalyses::all())
        }
    }

    struct PatternFallbackVerifier;
    impl VerifierPass<u64> for PatternFallbackVerifier {
        fn verify(
            &self,
            _pass_id: &str,
            _declared: Option<VersionLayer>,
            _before: &VersionChain,
            _after: &VersionChain,
            _state: &u64,
        ) -> KernelResult<VerificationOutcome> {
            Ok(VerificationOutcome::UndeclaredMutation {
                conservative_layer: VersionLayer::Pattern,
            })
        }
    }

    #[test]
    fn verifier_conservative_invalidation_never_rewinds_earlier_or_rhs_bumps() {
        let mut ctx = PassContext::new(VersionChain::new());
        let before = ctx.versions;
        let mut state = 0u64;
        run_verified_pass(
            &PartialBumpPass,
            &mut state,
            &mut ctx,
            Some(&PatternFallbackVerifier),
        )
        .unwrap();
        // Topology and rhs bumped during pass.run must NOT be rewound to `before`!
        assert_ne!(ctx.versions.topology, before.topology);
        assert_ne!(ctx.versions.rhs, before.rhs);
        assert_ne!(ctx.versions.pattern, before.pattern);
        assert_ne!(ctx.versions.numeric, before.numeric);
    }
}
