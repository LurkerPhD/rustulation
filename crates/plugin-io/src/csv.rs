//! Structured CSV comparison table exporter (`io.export_csv`) keyed by original
//! external node/element IDs for commercial solver benchmarking.

use std::collections::BTreeMap;
use std::fmt::Write as FmtWrite;
use std::fs;
use std::path::PathBuf;

use kernel::data_plane::{DType, DeviceKind, FieldBuffer};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::diagnostics::{LOC_ELEMENT_CENTER, LOC_GAUSS_POINT, LOC_GLOBAL, LOC_NODE};
use kits::variational::mesh::{CellType, ElemId, MeshIR, NodeId, PropertyId};
use kits::variational::solver::{ResultKey, ResultSink};

use crate::error::{fs_err, invalid_field_err, sanitize_filename_component};
use crate::vtu::{infer_tuples_and_components, DatasetKey, LOC_NODE_SMOOTHED};

/// Plugin identifier for the CSV export result sink.
pub const IO_EXPORT_CSV_ID: &str = "io.export_csv";

#[derive(Debug, Default, Clone)]
struct CsvStepBucket {
    node_fields: BTreeMap<String, FieldBuffer>,
    elem_fields: BTreeMap<String, FieldBuffer>,
    gauss_fields: BTreeMap<String, FieldBuffer>,
    global_fields: BTreeMap<String, FieldBuffer>,
}

/// Pluggable CSV result sink exporting per-node, per-element, per-Gauss-point, and
/// history tables keyed by original external IDs (`ExternalIdMap`).
#[derive(Debug, Clone)]
pub struct CsvSink {
    output_dir: PathBuf,
    mesh: MeshIR,
    steps: BTreeMap<DatasetKey, CsvStepBucket>,
    written_files: Vec<PathBuf>,
}

impl CsvSink {
    pub fn new(mesh: MeshIR, output_dir: impl Into<PathBuf>) -> KernelResult<Self> {
        mesh.validate()?;
        Ok(Self {
            output_dir: output_dir.into(),
            mesh,
            steps: BTreeMap::new(),
            written_files: Vec::new(),
        })
    }

    pub fn output_dir(&self) -> &PathBuf {
        &self.output_dir
    }

    pub fn written_files(&self) -> &[PathBuf] {
        &self.written_files
    }

    fn ordered_elements(&self) -> Vec<(ElemId, PropertyId, CellType)> {
        let mut elems = Vec::with_capacity(self.mesh.num_elements());
        for block in &self.mesh.blocks {
            for &eid in &block.elem_ids {
                elems.push((eid, block.property_id, block.cell_type));
            }
        }
        elems.sort_by_key(|(eid, _, _)| *eid);
        elems
    }

    fn write_nodes_csv(&self, prefix: &str, fields: &BTreeMap<String, FieldBuffer>) -> KernelResult<PathBuf> {
        let path = self.output_dir.join(format!("{prefix}_nodes.csv"));
        let mut out = String::new();
        out.push_str("external_node_id,x,y,z");

        let mut field_specs: Vec<(&String, &FieldBuffer, usize)> = Vec::with_capacity(fields.len());
        for (name, buf) in fields {
            let (_, ncomp) = infer_tuples_and_components(&buf.meta().shape, buf.len())?;
            append_component_headers(&mut out, name, ncomp);
            field_specs.push((name, buf, ncomp));
        }
        out.push('\n');

        let mut node_rows: Vec<(i64, usize)> = (0..self.mesh.num_nodes())
            .map(|i| {
                let ext = self
                    .mesh
                    .external_ids
                    .external_node_id(NodeId(i))
                    .unwrap_or((i + 1) as i64);
                (ext, i)
            })
            .collect();
        node_rows.sort_by_key(|(ext, _)| *ext);

        for (ext_id, idx) in node_rows {
            let [x, y, z] = self.mesh.coords[idx];
            let _ = write!(&mut out, "{ext_id},{x},{y},{z}");
            for (_, buf, ncomp) in &field_specs {
                append_tuple_values(&mut out, buf, idx, *ncomp)?;
            }
            out.push('\n');
        }

        fs::write(&path, out).map_err(|e| fs_err(path.display().to_string(), e))?;
        Ok(path)
    }

    fn write_elements_csv(&self, prefix: &str, fields: &BTreeMap<String, FieldBuffer>) -> KernelResult<PathBuf> {
        let path = self.output_dir.join(format!("{prefix}_elements.csv"));
        let mut out = String::new();
        out.push_str("external_elem_id,property_id,cell_type");

        let mut field_specs: Vec<(&String, &FieldBuffer, usize)> = Vec::with_capacity(fields.len());
        for (name, buf) in fields {
            let (_, ncomp) = infer_tuples_and_components(&buf.meta().shape, buf.len())?;
            append_component_headers(&mut out, name, ncomp);
            field_specs.push((name, buf, ncomp));
        }
        out.push('\n');

        let ordered = self.ordered_elements();
        let mut rows: Vec<(i64, usize, PropertyId, CellType)> = ordered
            .into_iter()
            .enumerate()
            .map(|(idx, (eid, pid, ct))| {
                let ext = self
                    .mesh
                    .external_ids
                    .external_elem_id(eid)
                    .unwrap_or((idx + 1) as i64);
                (ext, eid.0, pid, ct)
            })
            .collect();
        rows.sort_by_key(|(ext, _, _, _)| *ext);

        for (ext_id, idx, pid, ct) in rows {
            let _ = write!(&mut out, "{ext_id},{},{ct:?}", pid.0);
            for (_, buf, ncomp) in &field_specs {
                append_tuple_values(&mut out, buf, idx, *ncomp)?;
            }
            out.push('\n');
        }

        fs::write(&path, out).map_err(|e| fs_err(path.display().to_string(), e))?;
        Ok(path)
    }

    fn write_gauss_csv(&self, prefix: &str, fields: &BTreeMap<String, FieldBuffer>) -> KernelResult<PathBuf> {
        let path = self.output_dir.join(format!("{prefix}_gauss.csv"));
        let mut out = String::new();
        out.push_str("external_elem_id,property_id,gp_index");

        let mut field_specs: Vec<(&String, &FieldBuffer, usize, usize)> = Vec::with_capacity(fields.len());
        let mut common_tuples: Option<usize> = None;
        for (name, buf) in fields {
            let (tuples, ncomp) = infer_tuples_and_components(&buf.meta().shape, buf.len())?;
            if let Some(prev) = common_tuples {
                if prev != tuples {
                    return Err(invalid_field_err(format!(
                        "GaussPoint field '{}' has {} tuples, conflicting with other GaussPoint fields ({})",
                        name, tuples, prev
                    )));
                }
            } else {
                common_tuples = Some(tuples);
            }
            append_component_headers(&mut out, name, ncomp);
            field_specs.push((name, buf, tuples, ncomp));
        }
        out.push('\n');

        let total_gps = common_tuples.unwrap_or(0);
        let ordered = self.ordered_elements();
        let num_elems = ordered.len();
        let uniform_gps_per_elem = if num_elems > 0 && total_gps % num_elems == 0 {
            Some(total_gps / num_elems)
        } else {
            None
        };

        for gp_flat in 0..total_gps {
            let (ext_elem, prop_id, local_gp) = if let Some(gpe) = uniform_gps_per_elem {
                let e_idx = gp_flat / gpe;
                let (eid, pid, _) = ordered[e_idx];
                let ext = self
                    .mesh
                    .external_ids
                    .external_elem_id(eid)
                    .unwrap_or((e_idx + 1) as i64);
                (ext, pid.0, gp_flat % gpe)
            } else {
                (-1i64, 0u32, gp_flat)
            };
            let _ = write!(&mut out, "{ext_elem},{prop_id},{local_gp}");
            for (_, buf, _, ncomp) in &field_specs {
                append_tuple_values(&mut out, buf, gp_flat, *ncomp)?;
            }
            out.push('\n');
        }

        fs::write(&path, out).map_err(|e| fs_err(path.display().to_string(), e))?;
        Ok(path)
    }

    fn write_history_csv(&self) -> KernelResult<Option<PathBuf>> {
        let mut out = String::new();
        out.push_str("branch_id,subcase_id,step_id,location,field_name,tuple_index,component,value\n");
        let mut row_count = 0usize;

        for (dkey, bucket) in &self.steps {
            for (name, buf) in &bucket.global_fields {
                let (tuples, ncomp) = infer_tuples_and_components(&buf.meta().shape, buf.len())?;
                for t in 0..tuples {
                    for c in 0..ncomp {
                        let val = format_scalar(buf, t * ncomp + c)?;
                        let _ = writeln!(
                            &mut out,
                            "{},{},{},{},{},{},{},{}",
                            csv_escape(&dkey.branch_id),
                            dkey.subcase_id,
                            dkey.step_id,
                            csv_escape(buf.meta().location.as_str()),
                            csv_escape(name),
                            t,
                            c,
                            val
                        );
                        row_count += 1;
                    }
                }
            }
        }

        if row_count == 0 {
            return Ok(None);
        }
        let path = self.output_dir.join("history.csv");
        fs::write(&path, out).map_err(|e| fs_err(path.display().to_string(), e))?;
        Ok(Some(path))
    }
}

impl ResultSink for CsvSink {
    fn id(&self) -> &str {
        IO_EXPORT_CSV_ID
    }

    fn write_field(&mut self, key: &ResultKey, field: &FieldBuffer) -> KernelResult<()> {
        if field.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::DEVICE_MISMATCH,
                format!("CsvSink requires CPU FieldBuffer, got {:?}", field.device()),
            ));
        }

        let dkey = DatasetKey {
            branch_id: key.branch_id.clone(),
            subcase_id: key.subcase_id,
            step_id: key.step_id,
        };
        let bucket = self.steps.entry(dkey).or_default();
        let loc = key.location.as_str();
        let name = field.meta().name.clone();

        if loc == LOC_NODE
            || loc == LOC_NODE_SMOOTHED
            || loc.starts_with(&format!("{LOC_NODE_SMOOTHED}:"))
            || loc.starts_with("Node:prop_")
        {
            let (tuples, _) = infer_tuples_and_components(&field.meta().shape, field.len())?;
            if tuples != self.mesh.num_nodes() {
                return Err(invalid_field_err(format!(
                    "CSV nodal field '{}' has {} tuples, expected mesh.num_nodes() = {}",
                    name,
                    tuples,
                    self.mesh.num_nodes()
                )));
            }
            let target_name = if loc != LOC_NODE && bucket.node_fields.contains_key(&name) {
                format!("{name}__{}", sanitize_filename_component(loc))
            } else {
                name
            };
            bucket.node_fields.insert(target_name, field.clone());
        } else if loc == LOC_ELEMENT_CENTER {
            let (tuples, _) = infer_tuples_and_components(&field.meta().shape, field.len())?;
            if tuples != self.mesh.num_elements() {
                return Err(invalid_field_err(format!(
                    "CSV ElementCenter field '{}' has {} tuples, expected mesh.num_elements() = {}",
                    name,
                    tuples,
                    self.mesh.num_elements()
                )));
            }
            bucket.elem_fields.insert(name, field.clone());
        } else if loc == LOC_GAUSS_POINT {
            bucket.gauss_fields.insert(name, field.clone());
        } else if loc == LOC_GLOBAL || !loc.is_empty() {
            bucket.global_fields.insert(name, field.clone());
        } else {
            return Err(invalid_field_err("ResultKey location tag must not be empty"));
        }

        Ok(())
    }

    fn flush(&mut self) -> KernelResult<()> {
        fs::create_dir_all(&self.output_dir)
            .map_err(|e| fs_err(self.output_dir.display().to_string(), e))?;
        let mut files = Vec::new();

        for (dkey, bucket) in &self.steps {
            let prefix = format!(
                "{}_sc{}_step{}",
                sanitize_filename_component(&dkey.branch_id),
                dkey.subcase_id,
                dkey.step_id
            );
            if !bucket.node_fields.is_empty() {
                files.push(self.write_nodes_csv(&prefix, &bucket.node_fields)?);
            }
            if !bucket.elem_fields.is_empty() {
                files.push(self.write_elements_csv(&prefix, &bucket.elem_fields)?);
            }
            if !bucket.gauss_fields.is_empty() {
                files.push(self.write_gauss_csv(&prefix, &bucket.gauss_fields)?);
            }
        }

        if let Some(hist) = self.write_history_csv()? {
            files.push(hist);
        }

        self.written_files = files;
        Ok(())
    }
}

fn append_component_headers(out: &mut String, name: &str, ncomp: usize) {
    if ncomp <= 1 {
        out.push(',');
        out.push_str(&csv_escape(name));
    } else {
        for c in 0..ncomp {
            out.push(',');
            out.push_str(&csv_escape(&format!("{name}_{c}")));
        }
    }
}

fn append_tuple_values(
    out: &mut String,
    buf: &FieldBuffer,
    tuple_idx: usize,
    ncomp: usize,
) -> KernelResult<()> {
    let base = tuple_idx.checked_mul(ncomp).ok_or_else(|| {
        invalid_field_err("CSV tuple index multiplication overflow")
    })?;
    let end = base.checked_add(ncomp).ok_or_else(|| {
        invalid_field_err("CSV tuple slice end overflow")
    })?;
    if end > buf.len() {
        return Err(invalid_field_err(format!(
            "CSV field '{}' index range {}..{} out of bounds (len = {})",
            buf.meta().name,
            base,
            end,
            buf.len()
        )));
    }
    match buf.meta().dtype {
        DType::F64 => {
            let slice = buf.as_f64_slice()?;
            for &val in &slice[base..end] {
                let _ = write!(out, ",{val}");
            }
        }
        DType::Usize => {
            let slice = buf.as_usize_slice()?;
            for &val in &slice[base..end] {
                let _ = write!(out, ",{val}");
            }
        }
    }
    Ok(())
}

fn format_scalar(buf: &FieldBuffer, flat_idx: usize) -> KernelResult<String> {
    match buf.meta().dtype {
        DType::F64 => Ok(format!("{}", buf.as_f64_slice()?[flat_idx])),
        DType::Usize => Ok(format!("{}", buf.as_usize_slice()?[flat_idx])),
    }
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}
