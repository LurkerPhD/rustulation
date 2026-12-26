//! Heterogeneous degree-of-freedom ownership (`Node`, `Constraint`, `Element`) and layout.

use std::collections::{BTreeSet, HashMap};

use kernel::comm::PartitionedIndexMap;
use kernel::telemetry::KernelResult;
use serde::{Deserialize, Serialize};

use crate::variational::mesh::{ElemId, NodeId};

/// Constraint equation identifier used as a heterogeneous DOF owner for Lagrange multipliers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ConstraintId(pub u32);

/// Physical/algebraic kind of a degree of freedom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DofKind {
    Tx,
    Ty,
    Tz,
    Rx,
    Ry,
    Rz,
    LagrangeMultiplier,
    Internal(u16),
}

/// Heterogeneous owner of a degree of freedom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DofOwner {
    Node(NodeId),
    Constraint(ConstraintId),
    Element(ElemId),
}

/// Canonical `(owner, kind)` address of a single degree of freedom.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DofKey {
    pub owner: DofOwner,
    pub kind: DofKind,
}

impl DofKey {
    pub fn node(node: NodeId, kind: DofKind) -> Self {
        Self {
            owner: DofOwner::Node(node),
            kind,
        }
    }

    pub fn constraint(cid: ConstraintId) -> Self {
        Self {
            owner: DofOwner::Constraint(cid),
            kind: DofKind::LagrangeMultiplier,
        }
    }

    pub fn element_internal(elem: ElemId, slot: u16) -> Self {
        Self {
            owner: DofOwner::Element(elem),
            kind: DofKind::Internal(slot),
        }
    }
}

/// Builder activating DOFs on demand from element/constraint contributions.
#[derive(Debug, Default)]
pub struct DofLayoutBuilder {
    active: BTreeSet<DofKey>,
}

impl DofLayoutBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn activate(&mut self, owner: DofOwner, kind: DofKind) -> &mut Self {
        self.active.insert(DofKey { owner, kind });
        self
    }

    pub fn activate_node_dofs(&mut self, node: NodeId, kinds: &[DofKind]) -> &mut Self {
        for &kind in kinds {
            self.activate(DofOwner::Node(node), kind);
        }
        self
    }

    /// Builds a deterministic serial `DofLayout` (single partition, all DOFs owned).
    pub fn build_serial(self) -> DofLayout {
        let keys: Vec<DofKey> = self.active.into_iter().collect();
        let key_to_local: HashMap<DofKey, usize> = keys
            .iter()
            .copied()
            .enumerate()
            .map(|(i, k)| (k, i))
            .collect();
        let partition_map = PartitionedIndexMap::serial(keys.len());
        DofLayout {
            keys,
            key_to_local,
            partition_map,
        }
    }

    /// Builds a partitioned `DofLayout` with explicit owned and ghost global DOF mappings.
    pub fn build_partitioned(
        rank: usize,
        world_size: usize,
        owned: Vec<(DofKey, usize)>,
        ghosts: Vec<(DofKey, usize, usize)>,
    ) -> KernelResult<DofLayout> {
        let mut keys = Vec::with_capacity(owned.len() + ghosts.len());
        let mut owned_gids = Vec::with_capacity(owned.len());
        let mut ghost_entries = Vec::with_capacity(ghosts.len());

        for (k, gid) in owned {
            keys.push(k);
            owned_gids.push(gid);
        }
        for (k, gid, owner_rank) in ghosts {
            keys.push(k);
            ghost_entries.push((gid, owner_rank));
        }

        let partition_map =
            PartitionedIndexMap::try_new(rank, world_size, owned_gids, ghost_entries)?;
        let key_to_local: HashMap<DofKey, usize> = keys
            .iter()
            .copied()
            .enumerate()
            .map(|(i, k)| (k, i))
            .collect();
        Ok(DofLayout {
            keys,
            key_to_local,
            partition_map,
        })
    }
}

/// Immutable heterogeneous DOF layout mapping `(DofOwner, DofKind)` to local and global indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DofLayout {
    keys: Vec<DofKey>,
    key_to_local: HashMap<DofKey, usize>,
    partition_map: PartitionedIndexMap,
}

impl DofLayout {
    pub fn num_dofs(&self) -> usize {
        self.keys.len()
    }

    pub fn num_owned_dofs(&self) -> usize {
        self.partition_map.owned_len()
    }

    pub fn local_index(&self, owner: DofOwner, kind: DofKind) -> Option<usize> {
        self.key_to_local.get(&DofKey { owner, kind }).copied()
    }

    pub fn node_dof(&self, node: NodeId, kind: DofKind) -> Option<usize> {
        self.local_index(DofOwner::Node(node), kind)
    }

    pub fn key(&self, local_idx: usize) -> Option<DofKey> {
        self.keys.get(local_idx).copied()
    }

    pub fn keys(&self) -> &[DofKey] {
        &self.keys
    }

    pub fn partition_map(&self) -> &PartitionedIndexMap {
        &self.partition_map
    }

    pub fn dofs_of_owner(&self, owner: DofOwner) -> Vec<(DofKind, usize)> {
        self.keys
            .iter()
            .enumerate()
            .filter(|(_, k)| k.owner == owner)
            .map(|(idx, k)| (k.kind, idx))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heterogeneous_dof_owners_coexist_cleanly() {
        let mut b = DofLayoutBuilder::new();
        b.activate_node_dofs(NodeId(0), &[DofKind::Tx, DofKind::Ty]);
        b.activate(DofOwner::Constraint(ConstraintId(1)), DofKind::LagrangeMultiplier);
        b.activate(DofOwner::Element(ElemId(0)), DofKind::Internal(0));
        let layout = b.build_serial();

        assert_eq!(layout.num_dofs(), 4);
        assert!(layout.node_dof(NodeId(0), DofKind::Tx).is_some());
        assert!(layout.node_dof(NodeId(0), DofKind::Tz).is_none());
        assert!(layout
            .local_index(DofOwner::Constraint(ConstraintId(1)), DofKind::LagrangeMultiplier)
            .is_some());
        assert!(layout
            .local_index(DofOwner::Element(ElemId(0)), DofKind::Internal(0))
            .is_some());
    }
}
