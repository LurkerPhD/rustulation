//! Domain-agnostic immutable entity index sets (`EntitySet`) for L1 `kernel`.
//!
//! Represents any sorted, deduplicated subset of entity indices tagged with a [`LocationTag`]
//! (e.g. `"Node"`, `"Cell"`, `"Face"`, `"Particle"`, `"Entity"`). Supports zero-copy `Arc`
//! sharing in [`StateBag`] and exact set algebra (`union`, `intersect`, `difference`,
//! `complement`) with zero mesh or physics assumptions.

use std::any::Any;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::data_plane::LocationTag;
use crate::state_bag::StateArtifact;
use crate::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};

/// Error domain for L1 entity selection set operations.
pub const DOMAIN_SELECTION: &str = "kernel.selection";

fn sel_err(code: impl Into<String>, msg: impl Into<String>) -> DiagnosticError {
    DiagnosticError::new(ErrorDomain::new(DOMAIN_SELECTION).as_str(), code, msg)
}

/// Immutable, sorted, deduplicated index set tagged with a [`LocationTag`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntitySet {
    location: LocationTag,
    indices: Arc<[usize]>,
}

impl Serialize for EntitySet {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        #[derive(Serialize)]
        struct Repr<'a> {
            location: &'a LocationTag,
            indices: &'a [usize],
        }
        Repr {
            location: &self.location,
            indices: &self.indices,
        }
        .serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for EntitySet {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        struct Repr {
            location: LocationTag,
            indices: Vec<usize>,
        }
        let r = Repr::deserialize(deserializer)?;
        Ok(Self::new(r.location, r.indices))
    }
}

impl EntitySet {
    /// Builds a canonical sorted, deduplicated [`EntitySet`] from arbitrary indices.
    pub fn new(location: LocationTag, mut indices: Vec<usize>) -> Self {
        indices.sort_unstable();
        indices.dedup();
        Self {
            location,
            indices: Arc::from(indices),
        }
    }

    /// Creates an empty [`EntitySet`] for `location`.
    pub fn empty(location: LocationTag) -> Self {
        Self {
            location,
            indices: Arc::from(Vec::<usize>::new()),
        }
    }

    /// Creates a full `[0..count)` [`EntitySet`] for `location`.
    pub fn all(location: LocationTag, count: usize) -> Self {
        Self {
            location,
            indices: Arc::from((0..count).collect::<Vec<_>>()),
        }
    }

    pub fn location(&self) -> &LocationTag {
        &self.location
    }

    pub fn as_slice(&self) -> &[usize] {
        &self.indices
    }

    pub fn len(&self) -> usize {
        self.indices.len()
    }

    pub fn is_empty(&self) -> bool {
        self.indices.is_empty()
    }

    pub fn contains(&self, idx: usize) -> bool {
        self.indices.binary_search(&idx).is_ok()
    }

    pub fn iter(&self) -> std::slice::Iter<'_, usize> {
        self.indices.iter()
    }

    fn require_same_location(&self, other: &Self, op: &str) -> KernelResult<()> {
        if self.location != other.location {
            return Err(sel_err(
                ErrorCode::INVALID_ARGUMENT,
                format!(
                    "EntitySet::{op} location mismatch: '{}' vs '{}'",
                    self.location.as_str(),
                    other.location.as_str()
                ),
            ));
        }
        Ok(())
    }

    /// Returns `self ∪ other` in `O(|A| + |B|)` time.
    pub fn union(&self, other: &Self) -> KernelResult<Self> {
        self.require_same_location(other, "union")?;
        let (a, b) = (self.as_slice(), other.as_slice());
        let mut out = Vec::with_capacity(a.len() + b.len());
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            if a[i] < b[j] {
                out.push(a[i]);
                i += 1;
            } else if b[j] < a[i] {
                out.push(b[j]);
                j += 1;
            } else {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
        out.extend_from_slice(&a[i..]);
        out.extend_from_slice(&b[j..]);
        Ok(Self {
            location: self.location.clone(),
            indices: Arc::from(out),
        })
    }

    /// Returns `self ∩ other` in `O(|A| + |B|)` time.
    pub fn intersect(&self, other: &Self) -> KernelResult<Self> {
        self.require_same_location(other, "intersect")?;
        let (a, b) = (self.as_slice(), other.as_slice());
        let mut out = Vec::with_capacity(a.len().min(b.len()));
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            if a[i] < b[j] {
                i += 1;
            } else if b[j] < a[i] {
                j += 1;
            } else {
                out.push(a[i]);
                i += 1;
                j += 1;
            }
        }
        Ok(Self {
            location: self.location.clone(),
            indices: Arc::from(out),
        })
    }

    /// Returns `self \ other` in `O(|A| + |B|)` time.
    pub fn difference(&self, other: &Self) -> KernelResult<Self> {
        self.require_same_location(other, "difference")?;
        let (a, b) = (self.as_slice(), other.as_slice());
        let mut out = Vec::with_capacity(a.len());
        let (mut i, mut j) = (0, 0);
        while i < a.len() && j < b.len() {
            if a[i] < b[j] {
                out.push(a[i]);
                i += 1;
            } else if b[j] < a[i] {
                j += 1;
            } else {
                i += 1;
                j += 1;
            }
        }
        out.extend_from_slice(&a[i..]);
        Ok(Self {
            location: self.location.clone(),
            indices: Arc::from(out),
        })
    }

    /// Returns `[0..total_count) \ self`.
    pub fn complement(&self, total_count: usize) -> Self {
        let a = self.as_slice();
        let mut out = Vec::with_capacity(total_count.saturating_sub(a.len()));
        let mut j = 0usize;
        for idx in 0..total_count {
            while j < a.len() && a[j] < idx {
                j += 1;
            }
            if j < a.len() && a[j] == idx {
                continue;
            }
            out.push(idx);
        }
        Self {
            location: self.location.clone(),
            indices: Arc::from(out),
        }
    }
}

impl StateArtifact for EntitySet {
    fn type_tag(&self) -> &'static str {
        "core.entity_set"
    }

    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.indices.len() * std::mem::size_of::<usize>()
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entity_set_dedups_and_computes_exact_boolean_algebra() {
        let a = EntitySet::new(LocationTag::new("Cell"), vec![5, 1, 3, 1, 7]);
        let b = EntitySet::new(LocationTag::new("Cell"), vec![3, 4, 7, 9]);
        assert_eq!(a.as_slice(), &[1, 3, 5, 7]);
        assert!(a.contains(5) && !a.contains(4));

        assert_eq!(a.union(&b).unwrap().as_slice(), &[1, 3, 4, 5, 7, 9]);
        assert_eq!(a.intersect(&b).unwrap().as_slice(), &[3, 7]);
        assert_eq!(a.difference(&b).unwrap().as_slice(), &[1, 5]);
        assert_eq!(a.complement(8).as_slice(), &[0, 2, 4, 6]);

        let other_loc = EntitySet::new(LocationTag::new("Face"), vec![1]);
        assert!(a.union(&other_loc).is_err());
    }
}
