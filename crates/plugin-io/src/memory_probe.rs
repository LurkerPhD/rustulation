//! Zero-disk in-memory field probe sink (`io.memory_probe`) for `control` and `benchmarks`.
//!
//! Captures all `StepSnapshot` / `FieldBuffer` records in memory with zero filesystem I/O
//! and computes fast summary statistics (`min`, `max`, `mean`, `l2_norm`, `max_location`
//! carrying original external node/element IDs from `ExternalIdMap`).

use std::collections::BTreeMap;

use kernel::data_plane::{DType, DeviceKind, FieldBuffer, LocationTag};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::diagnostics::{LOC_ELEMENT_CENTER, LOC_GAUSS_POINT, LOC_NODE};
use kits::variational::mesh::{ElemId, ExternalIdMap, NodeId};
use kits::variational::solver::{ResultKey, ResultSink};
use serde::{Deserialize, Serialize};

use crate::error::invalid_field_err;
use crate::vtu::{infer_tuples_and_components, DatasetKey, LOC_NODE_SMOOTHED};

/// Plugin identifier for the zero-disk in-memory probe result sink.
pub const IO_MEMORY_PROBE_ID: &str = "io.memory_probe";

/// Location of an extremum inside a `FieldBuffer`, annotated with external ID when available.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FieldExtremaLocation {
    pub tuple_index: usize,
    pub component: usize,
    pub value: f64,
    pub external_id: Option<i64>,
}

/// Summary statistics over a captured `FieldBuffer`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FieldStats {
    pub name: String,
    pub location: LocationTag,
    pub shape: Vec<usize>,
    pub count: usize,
    pub num_components: usize,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub l2_norm: f64,
    pub max_abs: f64,
    pub min_location: FieldExtremaLocation,
    pub max_location: FieldExtremaLocation,
    pub max_abs_location: FieldExtremaLocation,
}

/// Single captured field record preserving insertion order and address.
#[derive(Debug, Clone)]
pub struct CapturedField {
    pub key: ResultKey,
    pub field: FieldBuffer,
}

/// Grouped in-memory snapshot for a single `(branch_id, subcase_id, step_id)`.
#[derive(Debug, Clone)]
pub struct StepSnapshot {
    pub branch_id: String,
    pub subcase_id: u32,
    pub step_id: u32,
    pub fields: BTreeMap<(LocationTag, String), FieldBuffer>,
}

impl StepSnapshot {
    pub fn get(&self, location: &LocationTag, field_name: &str) -> Option<&FieldBuffer> {
        self.fields.get(&(location.clone(), field_name.to_string()))
    }
}

/// Computes `min`, `max`, `mean`, `l2_norm`, and external-ID-annotated extrema locations for a `FieldBuffer`.
pub fn compute_field_stats(
    field: &FieldBuffer,
    location: &LocationTag,
    external_ids: Option<&ExternalIdMap>,
) -> KernelResult<FieldStats> {
    if field.device() != DeviceKind::Cpu {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::DEVICE_MISMATCH,
            format!(
                "compute_field_stats requires CPU FieldBuffer, got {:?}",
                field.device()
            ),
        ));
    }
    let total = field.len();
    if total == 0 {
        return Err(invalid_field_err(format!(
            "Cannot compute FieldStats on empty FieldBuffer '{}'",
            field.meta().name
        )));
    }
    let (tuples, ncomp) = infer_tuples_and_components(&field.meta().shape, total)?;
    let ncomp = ncomp.max(1);

    let values: Vec<f64> = match field.meta().dtype {
        DType::F64 => field.as_f64_slice()?.to_vec(),
        DType::Usize => field.as_usize_slice()?.iter().map(|&v| v as f64).collect(),
    };

    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    let mut max_abs_val = -1.0_f64;
    let mut min_idx = 0usize;
    let mut max_idx = 0usize;
    let mut max_abs_idx = 0usize;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;

    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(DiagnosticError::new(
                crate::error::DOMAIN_IO,
                "NON_FINITE_VALUE",
                format!(
                    "Non-finite value ({v}) encountered in FieldBuffer '{}' at flat index {idx}",
                    field.meta().name
                ),
            )
            .with_context_usize("flat_index", idx));
        }
        if v < min_val {
            min_val = v;
            min_idx = idx;
        }
        if v > max_val {
            max_val = v;
            max_idx = idx;
        }
        let av = v.abs();
        if av > max_abs_val {
            max_abs_val = av;
            max_abs_idx = idx;
        }
        sum += v;
        sum_sq += v * v;
    }

    let make_loc = |flat_idx: usize| -> FieldExtremaLocation {
        let tuple_index = flat_idx / ncomp;
        let component = flat_idx % ncomp;
        let ext = resolve_external_id(location.as_str(), tuple_index, tuples, external_ids);
        FieldExtremaLocation {
            tuple_index,
            component,
            value: values[flat_idx],
            external_id: ext,
        }
    };

    Ok(FieldStats {
        name: field.meta().name.clone(),
        location: location.clone(),
        shape: field.meta().shape.clone(),
        count: total,
        num_components: ncomp,
        min: min_val,
        max: max_val,
        mean: sum / (total as f64),
        l2_norm: sum_sq.sqrt(),
        max_abs: max_abs_val,
        min_location: make_loc(min_idx),
        max_location: make_loc(max_idx),
        max_abs_location: make_loc(max_abs_idx),
    })
}

fn resolve_external_id(
    location: &str,
    tuple_index: usize,
    total_tuples: usize,
    external_ids: Option<&ExternalIdMap>,
) -> Option<i64> {
    let map = external_ids?;
    if location == LOC_NODE
        || location == LOC_NODE_SMOOTHED
        || location.starts_with(&format!("{LOC_NODE_SMOOTHED}:"))
        || location.starts_with("Node:")
    {
        map.external_node_id(NodeId(tuple_index))
    } else if location == LOC_ELEMENT_CENTER {
        map.external_elem_id(ElemId(tuple_index))
    } else if location == LOC_GAUSS_POINT {
        let num_elems = map.elem_int_to_ext.len();
        if num_elems > 0 && total_tuples % num_elems == 0 {
            let gpe = total_tuples / num_elems;
            map.external_elem_id(ElemId(tuple_index / gpe))
        } else {
            None
        }
    } else {
        None
    }
}

/// Zero-disk in-memory `ResultSink` storing `StepSnapshot`s and computing `FieldStats`.
#[derive(Debug, Default, Clone)]
pub struct MemoryProbeSink {
    external_ids: Option<ExternalIdMap>,
    records: Vec<CapturedField>,
    snapshots: BTreeMap<DatasetKey, StepSnapshot>,
}

impl MemoryProbeSink {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_external_ids(external_ids: ExternalIdMap) -> Self {
        Self {
            external_ids: Some(external_ids),
            records: Vec::new(),
            snapshots: BTreeMap::new(),
        }
    }

    pub fn set_external_ids(&mut self, external_ids: ExternalIdMap) {
        self.external_ids = Some(external_ids);
    }

    pub fn records(&self) -> &[CapturedField] {
        &self.records
    }

    pub fn len(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn clear(&mut self) {
        self.records.clear();
        self.snapshots.clear();
    }

    pub fn step_snapshot(
        &self,
        branch_id: &str,
        subcase_id: u32,
        step_id: u32,
    ) -> Option<&StepSnapshot> {
        self.snapshots.get(&DatasetKey {
            branch_id: branch_id.to_string(),
            subcase_id,
            step_id,
        })
    }

    pub fn step_snapshots(&self) -> impl Iterator<Item = &StepSnapshot> {
        self.snapshots.values()
    }

    pub fn get(&self, key: &ResultKey, field_name: &str) -> Option<&FieldBuffer> {
        self.step_snapshot(&key.branch_id, key.subcase_id, key.step_id)
            .and_then(|s| s.get(&key.location, field_name))
    }

    pub fn stats(&self, key: &ResultKey, field_name: &str) -> KernelResult<FieldStats> {
        let field = self.get(key, field_name).ok_or_else(|| {
            invalid_field_err(format!(
                "Field '{}' not found in MemoryProbeSink for key {:?}",
                field_name, key
            ))
        })?;
        compute_field_stats(field, &key.location, self.external_ids.as_ref())
    }

    pub fn all_stats(&self) -> KernelResult<Vec<(ResultKey, FieldStats)>> {
        let mut out = Vec::with_capacity(self.records.len());
        for rec in &self.records {
            let stats = compute_field_stats(
                &rec.field,
                &rec.key.location,
                self.external_ids.as_ref(),
            )?;
            out.push((rec.key.clone(), stats));
        }
        Ok(out)
    }
}

impl ResultSink for MemoryProbeSink {
    fn id(&self) -> &str {
        IO_MEMORY_PROBE_ID
    }

    fn write_field(&mut self, key: &ResultKey, field: &FieldBuffer) -> KernelResult<()> {
        if field.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::DEVICE_MISMATCH,
                format!(
                    "MemoryProbeSink requires CPU FieldBuffer, got {:?}",
                    field.device()
                ),
            ));
        }
        self.records.push(CapturedField {
            key: key.clone(),
            field: field.clone(),
        });
        let dkey = DatasetKey {
            branch_id: key.branch_id.clone(),
            subcase_id: key.subcase_id,
            step_id: key.step_id,
        };
        let snap = self.snapshots.entry(dkey).or_insert_with(|| StepSnapshot {
            branch_id: key.branch_id.clone(),
            subcase_id: key.subcase_id,
            step_id: key.step_id,
            fields: BTreeMap::new(),
        });
        snap.fields
            .insert((key.location.clone(), field.meta().name.clone()), field.clone());
        Ok(())
    }
}
