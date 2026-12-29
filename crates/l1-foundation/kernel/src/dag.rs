//! Dependency DAG builder and scheduler with explicit serial collective-communication edges.
//!
//! `DagGraph` automatically inserts RAW/WAR/WAW edges from read/write slot declarations
//! and enforces a strict total order across all `CommSideEffect::Collective` nodes so
//! collective operations are never initiated out of order across partitions.

use std::collections::{BTreeSet, BinaryHeap};
use std::cmp::Reverse;

use serde::{Deserialize, Serialize};

use crate::plugin::{CommSideEffect, ThreadSafety};
use crate::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};

/// Node identifier within a `DagGraph`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DagNodeId(pub usize);

/// Declarative specification of a DAG execution node.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DagNodeSpec {
    pub name: String,
    pub read_slots: BTreeSet<String>,
    pub write_slots: BTreeSet<String>,
    pub comm_side_effect: CommSideEffect,
    pub thread_safety: ThreadSafety,
    pub explicit_deps: Vec<DagNodeId>,
}

impl DagNodeSpec {
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            read_slots: BTreeSet::new(),
            write_slots: BTreeSet::new(),
            comm_side_effect: CommSideEffect::None,
            thread_safety: ThreadSafety::SendSync,
            explicit_deps: Vec::new(),
        }
    }

    pub fn reads(mut self, slot: impl Into<String>) -> Self {
        self.read_slots.insert(slot.into());
        self
    }

    pub fn writes(mut self, slot: impl Into<String>) -> Self {
        self.write_slots.insert(slot.into());
        self
    }

    pub fn with_comm(mut self, comm: CommSideEffect) -> Self {
        self.comm_side_effect = comm;
        self
    }

    pub fn with_thread_safety(mut self, safety: ThreadSafety) -> Self {
        self.thread_safety = safety;
        self
    }

    pub fn depends_on(mut self, dep: DagNodeId) -> Self {
        self.explicit_deps.push(dep);
        self
    }
}

/// Reason a directed dependency edge exists in the DAG.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DagEdgeKind {
    DataDependency,
    ReadWriteConflict,
    WriteWriteConflict,
    CollectiveCommSerial,
    Explicit,
}

/// Directed edge `from -> to`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DagEdge {
    pub from: DagNodeId,
    pub to: DagNodeId,
    pub kind: DagEdgeKind,
}

/// Directed Acyclic Graph of operators with automatic conflict & collective-comm edge synthesis.
#[derive(Debug, Default, Clone)]
pub struct DagGraph {
    nodes: Vec<DagNodeSpec>,
    edges: BTreeSet<DagEdge>,
    last_collective: Option<DagNodeId>,
}

impl DagGraph {
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a node and synthesizes RAW/WAR/WAW, explicit, and serial collective-comm edges.
    pub fn add_node(&mut self, spec: DagNodeSpec) -> KernelResult<DagNodeId> {
        let id = DagNodeId(self.nodes.len());

        for &dep in &spec.explicit_deps {
            if dep.0 >= self.nodes.len() {
                return Err(DiagnosticError::new(
                    ErrorDomain::DAG,
                    ErrorCode::INVALID_ARGUMENT,
                    format!("Explicit dependency {:?} does not exist", dep),
                ));
            }
            self.edges.insert(DagEdge {
                from: dep,
                to: id,
                kind: DagEdgeKind::Explicit,
            });
        }

        for (prev_idx, prev) in self.nodes.iter().enumerate() {
            let prev_id = DagNodeId(prev_idx);

            // RAW: prev writes a slot that new reads.
            if !prev.write_slots.is_disjoint(&spec.read_slots) {
                self.edges.insert(DagEdge {
                    from: prev_id,
                    to: id,
                    kind: DagEdgeKind::DataDependency,
                });
            }
            // WAR: prev reads a slot that new writes.
            if !prev.read_slots.is_disjoint(&spec.write_slots) {
                self.edges.insert(DagEdge {
                    from: prev_id,
                    to: id,
                    kind: DagEdgeKind::ReadWriteConflict,
                });
            }
            // WAW: prev writes a slot that new writes.
            if !prev.write_slots.is_disjoint(&spec.write_slots) {
                self.edges.insert(DagEdge {
                    from: prev_id,
                    to: id,
                    kind: DagEdgeKind::WriteWriteConflict,
                });
            }
        }

        // Collective communication nodes MUST form a strict serial chain across all partitions.
        if spec.comm_side_effect == CommSideEffect::Collective {
            if let Some(prev_comm) = self.last_collective {
                self.edges.insert(DagEdge {
                    from: prev_comm,
                    to: id,
                    kind: DagEdgeKind::CollectiveCommSerial,
                });
            }
            self.last_collective = Some(id);
        }

        self.nodes.push(spec);
        Ok(id)
    }

    /// Inserts an explicit edge and validates acyclicity.
    pub fn add_edge(&mut self, from: DagNodeId, to: DagNodeId, kind: DagEdgeKind) -> KernelResult<()> {
        if from.0 >= self.nodes.len() || to.0 >= self.nodes.len() {
            return Err(DiagnosticError::new(
                ErrorDomain::DAG,
                ErrorCode::INVALID_ARGUMENT,
                format!("Edge {:?} -> {:?} references non-existent node", from, to),
            ));
        }
        let edge = DagEdge { from, to, kind };
        self.edges.insert(edge);
        if self.topological_order().is_err() {
            self.edges.remove(&edge);
            return Err(DiagnosticError::new(
                ErrorDomain::DAG,
                ErrorCode::DAG_CYCLE,
                format!("Adding edge {:?} -> {:?} introduces a cycle", from, to),
            ));
        }
        Ok(())
    }

    pub fn nodes(&self) -> &[DagNodeSpec] {
        &self.nodes
    }

    pub fn edges(&self) -> &BTreeSet<DagEdge> {
        &self.edges
    }

    /// Deterministic topological order (Kahn's algorithm with lowest-ID tie-breaking).
    pub fn topological_order(&self) -> KernelResult<Vec<DagNodeId>> {
        let n = self.nodes.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut indeg = vec![0usize; n];
        let mut seen = BTreeSet::new();

        for e in &self.edges {
            if seen.insert((e.from.0, e.to.0)) {
                adj[e.from.0].push(e.to.0);
                indeg[e.to.0] += 1;
            }
        }

        let mut ready: BinaryHeap<Reverse<usize>> = BinaryHeap::new();
        for (i, &d) in indeg.iter().enumerate() {
            if d == 0 {
                ready.push(Reverse(i));
            }
        }

        let mut order = Vec::with_capacity(n);
        while let Some(Reverse(u)) = ready.pop() {
            order.push(DagNodeId(u));
            for &v in &adj[u] {
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    ready.push(Reverse(v));
                }
            }
        }

        if order.len() != n {
            return Err(DiagnosticError::new(
                ErrorDomain::DAG,
                ErrorCode::DAG_CYCLE,
                "DAG contains a dependency cycle",
            ));
        }
        Ok(order)
    }

    /// Partitions nodes into execution waves where nodes in the same wave are
    /// mutually independent and thread-safe for concurrent execution.
    pub fn parallel_waves(&self) -> KernelResult<Vec<Vec<DagNodeId>>> {
        let n = self.nodes.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut indeg = vec![0usize; n];
        let mut seen = BTreeSet::new();
        for e in &self.edges {
            if seen.insert((e.from.0, e.to.0)) {
                adj[e.from.0].push(e.to.0);
                indeg[e.to.0] += 1;
            }
        }

        let mut remaining = n;
        let mut scheduled = vec![false; n];
        let mut waves = Vec::new();

        while remaining > 0 {
            let mut ready: Vec<usize> = (0..n)
                .filter(|&i| !scheduled[i] && indeg[i] == 0)
                .collect();
            if ready.is_empty() {
                return Err(DiagnosticError::new(
                    ErrorDomain::DAG,
                    ErrorCode::DAG_CYCLE,
                    "DAG contains a dependency cycle",
                ));
            }

            // Separate thread-safe parallelizable nodes from single-threaded nodes.
            let parallel_batch: Vec<usize> = ready
                .iter()
                .copied()
                .filter(|&i| self.nodes[i].thread_safety == ThreadSafety::SendSync)
                .collect();

            let chosen = if !parallel_batch.is_empty() {
                parallel_batch
            } else {
                // Run single-threaded nodes one at a time in deterministic order.
                vec![ready.remove(0)]
            };

            for &u in &chosen {
                scheduled[u] = true;
                remaining -= 1;
                for &v in &adj[u] {
                    indeg[v] -= 1;
                }
            }
            waves.push(chosen.into_iter().map(DagNodeId).collect());
        }

        Ok(waves)
    }

    /// Verifies that all collective-communication nodes are strictly serialized by directed paths.
    pub fn validate_comm_serialization(&self) -> KernelResult<()> {
        let collective_ids: Vec<usize> = self
            .nodes
            .iter()
            .enumerate()
            .filter(|(_, n)| n.comm_side_effect == CommSideEffect::Collective)
            .map(|(i, _)| i)
            .collect();
        if collective_ids.len() <= 1 {
            return Ok(());
        }

        let n = self.nodes.len();
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
        for e in &self.edges {
            adj[e.from.0].push(e.to.0);
        }

        for i in 0..collective_ids.len() {
            for j in (i + 1)..collective_ids.len() {
                let (a, b) = (collective_ids[i], collective_ids[j]);
                if !is_reachable(&adj, a, b) && !is_reachable(&adj, b, a) {
                    return Err(DiagnosticError::new(
                        ErrorDomain::DAG,
                        ErrorCode::COMM_ORDER_VIOLATION,
                        format!(
                            "Collective comm nodes {:?} and {:?} lack a serial dependency edge",
                            DagNodeId(a),
                            DagNodeId(b)
                        ),
                    ));
                }
            }
        }
        Ok(())
    }
}

fn is_reachable(adj: &[Vec<usize>], start: usize, target: usize) -> bool {
    let mut visited = vec![false; adj.len()];
    let mut stack = vec![start];
    while let Some(u) = stack.pop() {
        if u == target {
            return true;
        }
        if visited[u] {
            continue;
        }
        visited[u] = true;
        for &v in &adj[u] {
            if !visited[v] {
                stack.push(v);
            }
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rw_edges_and_collective_comm_serialization() {
        let mut dag = DagGraph::new();
        let n0 = dag
            .add_node(DagNodeSpec::new("assemble_a").writes("slot_a"))
            .unwrap();
        let n1 = dag
            .add_node(DagNodeSpec::new("assemble_b").writes("slot_b"))
            .unwrap();
        let c0 = dag
            .add_node(
                DagNodeSpec::new("reduce_1")
                    .reads("slot_a")
                    .with_comm(CommSideEffect::Collective),
            )
            .unwrap();
        let c1 = dag
            .add_node(
                DagNodeSpec::new("reduce_2")
                    .reads("slot_b")
                    .with_comm(CommSideEffect::Collective),
            )
            .unwrap();

        dag.validate_comm_serialization().unwrap();
        assert!(dag.edges().contains(&DagEdge {
            from: c0,
            to: c1,
            kind: DagEdgeKind::CollectiveCommSerial,
        }));

        let waves = dag.parallel_waves().unwrap();
        // n0 and n1 can run in parallel; c0 and c1 MUST be in separate waves.
        assert_eq!(waves[0], vec![n0, n1]);
        assert_eq!(waves[1], vec![c0]);
        assert_eq!(waves[2], vec![c1]);
    }

    #[test]
    fn cycle_detection_rejects_back_edge() {
        let mut dag = DagGraph::new();
        let a = dag.add_node(DagNodeSpec::new("a").writes("x")).unwrap();
        let b = dag.add_node(DagNodeSpec::new("b").reads("x")).unwrap();
        let err = dag.add_edge(b, a, DagEdgeKind::Explicit).unwrap_err();
        assert_eq!(err.code.as_str(), ErrorCode::DAG_CYCLE);
    }

    #[test]
    fn war_waw_conflicts_and_single_thread_wave_isolation() {
        let mut dag = DagGraph::new();
        let r0 = dag.add_node(DagNodeSpec::new("read_x").reads("x")).unwrap();
        let w0 = dag.add_node(DagNodeSpec::new("write_x_1").writes("x")).unwrap();
        let w1 = dag.add_node(DagNodeSpec::new("write_x_2").writes("x")).unwrap();
        assert!(dag.edges().contains(&DagEdge {
            from: r0,
            to: w0,
            kind: DagEdgeKind::ReadWriteConflict,
        }));
        assert!(dag.edges().contains(&DagEdge {
            from: w0,
            to: w1,
            kind: DagEdgeKind::WriteWriteConflict,
        }));

        let mut st_dag = DagGraph::new();
        let s0 = st_dag
            .add_node(DagNodeSpec::new("st_0").with_thread_safety(ThreadSafety::SingleThread))
            .unwrap();
        let s1 = st_dag
            .add_node(DagNodeSpec::new("st_1").with_thread_safety(ThreadSafety::SingleThread))
            .unwrap();
        let waves = st_dag.parallel_waves().unwrap();
        assert_eq!(waves, vec![vec![s0], vec![s1]]);
    }

    #[test]
    fn validate_comm_serialization_rejects_non_total_order_v_shape() {
        // Construct c0 -> c1 <- c2 where c0 and c2 are unordered despite consecutive pairs being connected.
        let mut dag = DagGraph {
            nodes: vec![
                DagNodeSpec::new("c0").with_comm(CommSideEffect::Collective),
                DagNodeSpec::new("c1").with_comm(CommSideEffect::Collective),
                DagNodeSpec::new("c2").with_comm(CommSideEffect::Collective),
            ],
            edges: BTreeSet::new(),
            last_collective: None,
        };
        dag.edges.insert(DagEdge {
            from: DagNodeId(0),
            to: DagNodeId(1),
            kind: DagEdgeKind::Explicit,
        });
        dag.edges.insert(DagEdge {
            from: DagNodeId(2),
            to: DagNodeId(1),
            kind: DagEdgeKind::Explicit,
        });
        let err = dag.validate_comm_serialization().unwrap_err();
        assert_eq!(err.code.as_str(), ErrorCode::COMM_ORDER_VIOLATION);
    }
}
