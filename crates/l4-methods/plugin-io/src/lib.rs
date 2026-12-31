//! Pluggable field result sinks (`VTU`/`PVD`, `XDMF 3.0 + Binary`, `CSV`, `MemoryProbe`),
//! `JsonlEventSink` + static HTML dashboard renderer, and lossless `DirectoryCheckpointStore`.

pub mod archive;
pub mod checkpoint;
pub mod csv;
pub mod error;
pub mod events;
pub mod f06;
pub mod memory_probe;
pub mod op2;
pub mod profiler;
#[cfg(feature = "sqlite")]
pub mod sqlite;
pub mod vtu;
pub mod xdmf;

pub use archive::{
    ArchiveDType, ArchiveDatasetEntry, ArchiveManifest, RresArchiveReader, RresArchiveWriter,
    IO_ARCHIVE_RRES_ID,
};
pub use checkpoint::{
    CheckpointBufferEntry, CheckpointBundle, CheckpointMetadata, DirectoryCheckpointStore,
    IO_CHECKPOINT_DIR_ID,
};
pub use csv::{CsvSink, IO_EXPORT_CSV_ID};
pub use error::{IoPluginError, DOMAIN_IO};
pub use f06::{
    export_f06_displacements, export_f06_eigenvalues, export_f06_spc_forces, write_f06_file,
    F06Config, IO_EXPORT_F06_ID,
};
pub use op2::{
    read_op2_tables, Op2EigenRow, Op2NodalRow, Op2Table, Op2Writer, IO_EXPORT_OP2_ID,
};
pub use events::{
    read_events_jsonl, render_static_dashboard_from_dir, render_static_dashboard_html,
    summarize_events, write_static_dashboard_html, BranchSummary, EquilibriumSummary,
    JsonlEventSink, PeakMetric, ProgressSummary, ResidualPoint, RunSummary, TimingSummary,
    IO_JSONL_EVENTS_ID,
};
pub use memory_probe::{
    compute_field_stats, CapturedField, FieldExtremaLocation, FieldStats, MemoryProbeSink,
    StepSnapshot, IO_MEMORY_PROBE_ID,
};
pub use profiler::{
    build_chrome_trace_json, build_folded_stacks, build_profile_report, profiler_trace_descriptor,
    CounterSample, ProfileEntry, ProfileReport, ProfilerConfig, TraceProfilerPlugin,
    IO_PROFILER_TRACE_ID,
};
#[cfg(feature = "sqlite")]
pub use sqlite::{
    EvaluationRecord, EventRecord, InteractionRecord, MutationRecord, SessionRecord,
    SnapshotRecord, SolverBenchmarkRecord, SolverCalibrationRecommendation, SqliteEventSink,
    SqliteSessionStore, IO_SQLITE_STORE_ID,
};
pub use vtu::{
    decode_vtk_binary_uncompressed, decode_vtk_binary_zlib, decode_vtk_f64_array,
    decode_vtk_i64_array, decode_vtk_u32_array, decode_vtk_u8_array,
    encode_vtk_binary_uncompressed, encode_vtk_binary_zlib, smooth_element_field_per_property,
    DatasetKey, PropertySmoothedField, PvdEntry, VtuCompression, VtuPvdConfig, VtuPvdSink,
    DEFAULT_VTK_ZLIB_BLOCK_SIZE, IO_EXPORT_VTU_ID, LOC_NODE_SMOOTHED,
};
pub use xdmf::{
    read_xdmf_heavy_f64, read_xdmf_heavy_i32, read_xdmf_heavy_i64, xdmf_topology_spec, XdmfConfig,
    XdmfExportReport, XdmfFieldRecord, XdmfSink, XdmfStepManifest, XdmfTopologySpec,
    IO_XDMF_PLUGIN_ID,
};

use std::collections::BTreeSet;

use kernel::plugin::{
    CommSideEffect, PluginDescriptor, PluginLifecycle, PluginRegistry, ThreadSafety,
};
use kernel::telemetry::KernelResult;
use serde_json::json;

/// Plugin slot for field result sinks (`VtuPvdSink`, `CsvSink`, `MemoryProbeSink`).
pub const RESULT_SINK_SLOT: &str = "result_sink";

/// Plugin slot for telemetry event sinks (`JsonlEventSink`).
pub const EVENT_SINK_SLOT: &str = "event_sink";

/// Plugin slot for snapshot checkpoint stores (`DirectoryCheckpointStore`).
pub const CHECKPOINT_STORE_SLOT: &str = "checkpoint_store";

/// Plugin slot for local session/history persistence stores (`SqliteSessionStore`).
pub const SESSION_STORE_SLOT: &str = "session_store";

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Static `PluginDescriptor` for `io.export_vtu`.
pub fn export_vtu_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        IO_EXPORT_VTU_ID,
        RESULT_SINK_SLOT,
        crate_version(),
        "Pure-Rust Binary Base64 / zlib VTK XML UnstructuredGrid (.vtu) and ParaView (.pvd) result sink",
    );
    desc.provides = vec![RESULT_SINK_SLOT.to_string(), "io.vtu".to_string(), "io.pvd".to_string()];
    desc.requires = vec!["mesh_ir".to_string()];
    desc.read_slots = BTreeSet::from(["mesh_ir".to_string(), "field_buffer".to_string()]);
    desc.write_slots = BTreeSet::from(["vtu_output".to_string(), "pvd_output".to_string()]);
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "VTU/PVD Result Sink Configuration",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "output_dir": { "type": "string" },
            "collection_name": { "type": "string", "default": "results" },
            "compression": { "type": "string", "enum": ["none", "zlib"], "default": "zlib" },
            "include_external_ids": { "type": "boolean", "default": true },
            "per_property_group_smoothing": { "type": "boolean", "default": true }
        },
        "required": ["output_dir"]
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc
}

/// Static `PluginDescriptor` for `io.export_csv`.
pub fn export_csv_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        IO_EXPORT_CSV_ID,
        RESULT_SINK_SLOT,
        crate_version(),
        "Structured per-node, per-element, per-Gauss-point, and history CSV result sink keyed by ExternalIdMap",
    );
    desc.provides = vec![RESULT_SINK_SLOT.to_string(), "io.csv".to_string()];
    desc.requires = vec!["mesh_ir".to_string()];
    desc.read_slots = BTreeSet::from(["mesh_ir".to_string(), "field_buffer".to_string()]);
    desc.write_slots = BTreeSet::from(["csv_output".to_string()]);
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "CSV Result Sink Configuration",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "output_dir": { "type": "string" }
        },
        "required": ["output_dir"]
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc
}

/// Static `PluginDescriptor` for `io.memory_probe`.
pub fn memory_probe_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        IO_MEMORY_PROBE_ID,
        RESULT_SINK_SLOT,
        crate_version(),
        "Zero-disk in-memory StepSnapshot/FieldBuffer capture and summary statistics sink",
    );
    desc.provides = vec![RESULT_SINK_SLOT.to_string(), "io.memory_probe".to_string()];
    desc.read_slots = BTreeSet::from(["field_buffer".to_string()]);
    desc.write_slots = BTreeSet::from(["memory_probe_state".to_string()]);
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "MemoryProbe Result Sink Configuration",
        "type": "object",
        "additionalProperties": false,
        "properties": {}
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc
}

/// Static `PluginDescriptor` for `io.jsonl_events`.
pub fn jsonl_events_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        IO_JSONL_EVENTS_ID,
        EVENT_SINK_SLOT,
        crate_version(),
        "Structured events.jsonl streaming sink with summary.json aggregation and static HTML dashboard export",
    );
    desc.provides = vec![
        EVENT_SINK_SLOT.to_string(),
        "io.jsonl".to_string(),
        "io.static_html_dashboard".to_string(),
    ];
    desc.write_slots = BTreeSet::from(["events_jsonl".to_string(), "summary_json".to_string()]);
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "JSONL Event Sink Configuration",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "run_dir": { "type": "string" }
        },
        "required": ["run_dir"]
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc
}

/// Static `PluginDescriptor` for `io.checkpoint_dir`.
pub fn checkpoint_dir_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        IO_CHECKPOINT_DIR_ID,
        CHECKPOINT_STORE_SLOT,
        crate_version(),
        "Lossless binary+JSON directory-backed checkpoint persistence store with FNV-1a checksum verification",
    );
    desc.provides = vec![
        CHECKPOINT_STORE_SLOT.to_string(),
        "io.checkpoint".to_string(),
    ];
    desc.read_slots = BTreeSet::from(["field_buffer".to_string(), "snapshot_meta".to_string()]);
    desc.write_slots = BTreeSet::from(["checkpoint_dir".to_string()]);
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Directory Checkpoint Store Configuration",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "root_dir": { "type": "string" }
        },
        "required": ["root_dir"]
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc
}

/// Static `PluginDescriptor` for `io.sqlite_store`.
#[cfg(feature = "sqlite")]
pub fn sqlite_store_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        IO_SQLITE_STORE_ID,
        SESSION_STORE_SLOT,
        crate_version(),
        "Local bundled SQLite session, interaction (FTS5), telemetry event, snapshot, mutation, and evaluation store",
    );
    desc.provides = vec![
        SESSION_STORE_SLOT.to_string(),
        EVENT_SINK_SLOT.to_string(),
        "io.sqlite".to_string(),
        "io.fts5".to_string(),
    ];
    desc.write_slots = BTreeSet::from(["sqlite_db".to_string()]);
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "SQLite Session & Event Store Configuration",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "db_path": { "type": "string" }
        },
        "required": ["db_path"]
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc
}

/// Static `PluginDescriptor` for `io.xdmf_binary`.
pub fn xdmf_binary_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        IO_XDMF_PLUGIN_ID,
        RESULT_SINK_SLOT,
        crate_version(),
        "Pure-Rust contiguous raw binary (.bin) + XDMF 3.0 XML (.xmf) temporal collection result sink",
    );
    desc.provides = vec![
        RESULT_SINK_SLOT.to_string(),
        "io.xdmf".to_string(),
        "io.xdmf_binary".to_string(),
    ];
    desc.requires = vec!["mesh_ir".to_string()];
    desc.read_slots = BTreeSet::from(["mesh_ir".to_string(), "field_buffer".to_string()]);
    desc.write_slots = BTreeSet::from([
        "xdmf_output".to_string(),
        "binary_heavy_data".to_string(),
    ]);
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "XDMF 3.0 Raw Binary Result Sink Configuration",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "output_dir": { "type": "string" },
            "collection_name": { "type": "string", "default": "results" },
            "include_external_ids": { "type": "boolean", "default": true },
            "write_manifest_sidecar": { "type": "boolean", "default": true }
        },
        "required": ["output_dir"]
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Session;
    desc
}

/// Static `PluginDescriptor` for `io.export_f06`.
pub fn export_f06_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        IO_EXPORT_F06_ID,
        RESULT_SINK_SLOT,
        crate_version(),
        "NASTRAN-compatible .f06 tabular text exporter (displacements, SPC forces, real eigenvalues)",
    );
    desc.provides = vec![RESULT_SINK_SLOT.to_string(), "io.f06".to_string()];
    desc.requires = vec!["mesh_ir".to_string()];
    desc.read_slots = BTreeSet::from(["mesh_ir".to_string(), "field_buffer".to_string()]);
    desc.write_slots = BTreeSet::from(["f06_output".to_string()]);
    desc.param_schema = json!({
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "NASTRAN .f06 Text Exporter Configuration",
        "type": "object",
        "additionalProperties": false,
        "properties": {
            "title": { "type": "string" },
            "subtitle": { "type": "string" },
            "label": { "type": "string" }
        }
    });
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

/// Returns all static `PluginDescriptor`s exposed by `plugin-io`.
pub fn plugin_descriptors() -> Vec<PluginDescriptor> {
    #[allow(unused_mut)]
    let mut descriptors = vec![
        export_vtu_descriptor(),
        xdmf_binary_descriptor(),
        export_csv_descriptor(),
        export_f06_descriptor(),
        memory_probe_descriptor(),
        jsonl_events_descriptor(),
        checkpoint_dir_descriptor(),
        profiler_trace_descriptor(),
    ];
    #[cfg(feature = "sqlite")]
    descriptors.push(sqlite_store_descriptor());
    descriptors
}

/// Registers all `plugin-io` descriptors into a `PluginRegistry`.
pub fn register_plugins(registry: &mut PluginRegistry) -> KernelResult<()> {
    for desc in plugin_descriptors() {
        registry.register(desc)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::collections::BTreeMap;
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use kernel::data_plane::{FieldBuffer, LocationTag};
    use kernel::pass::VersionChain;
    use kernel::plugin::PluginRegistry;
    use kernel::session::{RetentionPolicy, SnapshotId};
    use kernel::telemetry::{DiagnosticError, Event, EventKind, EventSink};
    use kits::diagnostics::{LOC_ELEMENT_CENTER, LOC_GAUSS_POINT, LOC_GLOBAL, LOC_NODE};
    use fem_ir::builtin::generate_quad4_grid;
    use fem_ir::mesh::{CellType, ElemId, ElementBlock, ExternalIdMap, MeshIR, NodeId, PropertyId};
    use fem_ir::solver::{ResultKey, ResultSink};
    use quick_xml::events::Event as XmlEvent;
    use quick_xml::{Reader, XmlVersion};

    static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_test_dir(tag: &str) -> PathBuf {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rustulation_plugin_io_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create temp test dir");
        dir
    }

    fn assert_send_sync<T: Send + Sync>() {}

    /// Builds a 2-element Quad4 mesh with TWO distinct PropertyIds sharing interface nodes
    /// and custom non-contiguous ExternalIdMap IDs (nodes 101..106, elems 5001..5002).
    fn two_property_quad4_mesh() -> MeshIR {
        // 6 nodes: (0,0), (1,0), (2,0), (0,1), (1,1), (2,1)
        let coords = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
        ];
        let mut b1 = ElementBlock::new(CellType::Quad4, PropertyId(10));
        b1.push_element(ElemId(0), &[NodeId(0), NodeId(1), NodeId(4), NodeId(3)])
            .unwrap();
        let mut b2 = ElementBlock::new(CellType::Quad4, PropertyId(20));
        b2.push_element(ElemId(1), &[NodeId(1), NodeId(2), NodeId(5), NodeId(4)])
            .unwrap();

        let mut ext = ExternalIdMap::default();
        let ext_nodes = [101i64, 102, 105, 201, 202, 205];
        for (i, &en) in ext_nodes.iter().enumerate() {
            ext.node_int_to_ext.push(en);
            ext.node_ext_to_int.insert(en, NodeId(i));
        }
        let ext_elems = [5001i64, 5002];
        for (i, &ee) in ext_elems.iter().enumerate() {
            ext.elem_int_to_ext.push(ee);
            ext.elem_ext_to_int.insert(ee, ElemId(i));
        }

        let mesh = MeshIR {
            coords,
            blocks: vec![b1, b2],
            groups: vec![],
            frames: BTreeMap::new(),
            node_frames: BTreeMap::new(),
            external_ids: ext,
            units_tag: Some("mm-N-MPa".to_string()),
        };
        mesh.validate().unwrap();
        mesh
    }

    #[derive(Debug, Default)]
    struct ParsedVtu {
        vtk_compressor: Option<String>,
        piece_num_points: Option<usize>,
        piece_num_cells: Option<usize>,
        point_data_parent: Option<String>,
        cell_data_parent: Option<String>,
        points_parent: Option<String>,
        cells_parent: Option<String>,
        arrays: BTreeMap<(String, String), (String, usize, String)>, // (section, name) -> (type, ncomp, text)
    }

    fn parse_vtu_with_quick_xml(xml: &str) -> ParsedVtu {
        let mut reader = Reader::from_str(xml);
        reader.config_mut().trim_text(true);
        let mut parsed = ParsedVtu::default();
        let mut stack: Vec<String> = Vec::new();
        let mut active_array: Option<(String, String, String, usize)> = None;

        loop {
            match reader.read_event().expect("valid VTU XML") {
                XmlEvent::Start(e) => {
                    let tag = e.name().as_ref().to_string();
                    let parent = stack.last().cloned();
                    match tag.as_str() {
                        "VTKFile" => {
                            for attr in e.attributes().flatten() {
                                let k = attr.key.as_ref();
                                let v = attr.normalized_value(XmlVersion::default()).unwrap().into_owned();
                                if k == "compressor" {
                                    parsed.vtk_compressor = Some(v);
                                }
                            }
                        }
                        "Piece" => {
                            for attr in e.attributes().flatten() {
                                let k = attr.key.as_ref();
                                let v = attr.normalized_value(XmlVersion::default()).unwrap().into_owned();
                                if k == "NumberOfPoints" {
                                    parsed.piece_num_points = Some(v.parse().unwrap());
                                } else if k == "NumberOfCells" {
                                    parsed.piece_num_cells = Some(v.parse().unwrap());
                                }
                            }
                        }
                        "PointData" => parsed.point_data_parent = parent,
                        "CellData" => parsed.cell_data_parent = parent,
                        "Points" => parsed.points_parent = parent,
                        "Cells" => parsed.cells_parent = parent,
                        "DataArray" => {
                            let mut name = String::new();
                            let mut dtype = String::new();
                            let mut ncomp = 1usize;
                            for attr in e.attributes().flatten() {
                                let k = attr.key.as_ref();
                                let v = attr.normalized_value(XmlVersion::default()).unwrap().into_owned();
                                match k {
                                    "Name" => name = v,
                                    "type" => dtype = v,
                                    "NumberOfComponents" => ncomp = v.parse().unwrap(),
                                    _ => {}
                                }
                            }
                            let section = parent.unwrap_or_default();
                            active_array = Some((section, name, dtype, ncomp));
                        }
                        _ => {}
                    }
                    stack.push(tag);
                }
                XmlEvent::Text(t) => {
                    if let Some((ref section, ref name, ref dtype, ncomp)) = active_array {
                        let text = t.xml_content(XmlVersion::default()).into_owned();
                        parsed.arrays.insert(
                            (section.clone(), name.clone()),
                            (dtype.clone(), ncomp, text),
                        );
                    }
                }
                XmlEvent::End(e) => {
                    let tag = e.name().as_ref().to_string();
                    if tag == "DataArray" {
                        active_array = None;
                    }
                    let popped = stack.pop();
                    assert_eq!(popped.as_deref(), Some(tag.as_str()));
                }
                XmlEvent::Eof => break,
                _ => {}
            }
        }
        assert!(stack.is_empty(), "Unbalanced XML tags: {stack:?}");
        parsed
    }

    #[test]
    fn plugin_types_are_send_sync_and_register_cleanly() {
        assert_send_sync::<VtuPvdSink>();
        assert_send_sync::<XdmfSink>();
        assert_send_sync::<CsvSink>();
        assert_send_sync::<MemoryProbeSink>();
        assert_send_sync::<JsonlEventSink>();
        assert_send_sync::<DirectoryCheckpointStore>();
        #[cfg(feature = "sqlite")]
        {
            assert_send_sync::<SqliteSessionStore>();
            assert_send_sync::<SqliteEventSink>();
        }

        let mut reg = PluginRegistry::new();
        register_plugins(&mut reg).unwrap();
        assert!(reg.get(IO_EXPORT_VTU_ID).is_some());
        assert!(reg.get(IO_XDMF_PLUGIN_ID).is_some());
        assert!(reg.get(IO_EXPORT_CSV_ID).is_some());
        assert!(reg.get(IO_EXPORT_F06_ID).is_some());
        assert!(reg.get(IO_MEMORY_PROBE_ID).is_some());
        assert!(reg.get(IO_JSONL_EVENTS_ID).is_some());
        assert!(reg.get(IO_CHECKPOINT_DIR_ID).is_some());
        #[cfg(feature = "sqlite")]
        {
            assert!(reg.get(IO_SQLITE_STORE_ID).is_some());
            assert_eq!(reg.by_slot(SESSION_STORE_SLOT).len(), 1);
        }
        assert_eq!(reg.by_slot(RESULT_SINK_SLOT).len(), 5);
        assert_eq!(reg.by_slot(EVENT_SINK_SLOT).len(), 1);
        assert_eq!(reg.by_slot(CHECKPOINT_STORE_SLOT).len(), 1);
    }

    #[test]
    fn vtu_pvd_valid_xml_piece_nesting_exact_base64_and_zlib_roundtrip_and_property_separation() {
        let mesh = two_property_quad4_mesh();

        // Nodal displacement (6 nodes x 3 comps) with exact bit-sensitive f64 values.
        let disp_vals: Vec<f64> = vec![
            0.0, 0.0, 0.0,
            1.234567890123456e-3, -9.876543210987654e-4, 0.0,
            2.5e-3, -1.5e-3, 1.0e-12,
            0.0, 4.2e-4, -0.0,
            1.111111111111111e-3, -2.222222222222222e-3, 3.333333333333333e-15,
            2.718281828459045e-3, -3.141592653589793e-3, 0.0,
        ];
        let disp_buf = FieldBuffer::new_f64(
            "displacement",
            vec![6, 3],
            LocationTag::new(LOC_NODE),
            Some("mm".to_string()),
            disp_vals.clone(),
        )
        .unwrap();

        // Raw ElementCenter stress (2 elements x 6 comps): prop 10 = 100 MPa, prop 20 = 250 MPa.
        let elem_stress_vals = vec![
            100.0, 10.0, 0.0, 5.0, 0.0, 0.0, // elem 0 (prop 10)
            250.0, 20.0, 0.0, 15.0, 0.0, 0.0, // elem 1 (prop 20)
        ];
        let elem_stress = FieldBuffer::new_f64(
            "stress",
            vec![2, 6],
            LocationTag::new(LOC_ELEMENT_CENTER),
            Some("MPa".to_string()),
            elem_stress_vals.clone(),
        )
        .unwrap();

        // Raw GaussPoint stress (2 elems * 4 GPs = 8 tuples x 6 comps = 48 f64s).
        let gp_stress_vals: Vec<f64> = (0..48).map(|i| 100.0 + (i as f64) * 1.125).collect();
        let gp_stress = FieldBuffer::new_f64(
            "stress_gp",
            vec![8, 6],
            LocationTag::new(LOC_GAUSS_POINT),
            Some("MPa".to_string()),
            gp_stress_vals.clone(),
        )
        .unwrap();

        for (label, compression) in [
            ("uncompressed", VtuCompression::None),
            // Use small block_size=64 bytes to thoroughly exercise multi-block zlib encoding/decoding!
            (
                "zlib_multiblock",
                VtuCompression::Zlib {
                    level: 6,
                    block_size: 64,
                },
            ),
        ] {
            let dir = temp_test_dir(&format!("vtu_{label}"));
            let mut cfg = VtuPvdConfig::new(&dir);
            cfg.compression = compression;
            let mut sink = VtuPvdSink::new(mesh.clone(), cfg).unwrap();

            sink.set_timestep("main", 1, 0, 0.0);
            sink.set_timestep("main", 1, 1, 0.5);
            sink.set_timestep("branch_b", 2, 1, 1.0);

            let key_node = ResultKey {
                branch_id: "main".to_string(),
                subcase_id: 1,
                step_id: 1,
                location: LocationTag::new(LOC_NODE),
            };
            let key_elem = ResultKey {
                branch_id: "main".to_string(),
                subcase_id: 1,
                step_id: 1,
                location: LocationTag::new(LOC_ELEMENT_CENTER),
            };
            let key_gp = ResultKey {
                branch_id: "main".to_string(),
                subcase_id: 1,
                step_id: 1,
                location: LocationTag::new(LOC_GAUSS_POINT),
            };
            let key_branch_b = ResultKey {
                branch_id: "branch_b".to_string(),
                subcase_id: 2,
                step_id: 1,
                location: LocationTag::new(LOC_NODE),
            };

            sink.write_field(&key_node, &disp_buf).unwrap();
            sink.write_field(&key_elem, &elem_stress).unwrap();
            sink.write_field(&key_gp, &gp_stress).unwrap();
            // Per-property smoothed nodal fields MUST stay strictly separated across PropertyId 10 vs 20!
            sink.write_per_property_smoothed("main", 1, 1, &elem_stress)
                .unwrap();
            sink.write_field(&key_branch_b, &disp_buf).unwrap();
            sink.flush().unwrap();

            assert_eq!(sink.written_entries().len(), 2);

            // Parse and validate the `.vtu` file for main/sc1/step1 with quick-xml Reader.
            let main_entry = sink
                .written_entries()
                .iter()
                .find(|e| e.branch_id == "main" && e.subcase_id == 1 && e.step_id == 1)
                .expect("main entry");
            let vtu_xml = fs::read_to_string(&main_entry.full_path).unwrap();
            let parsed = parse_vtu_with_quick_xml(&vtu_xml);

            // 1. Strict `<Piece>` nesting check for all four geometry/attribute containers!
            assert_eq!(parsed.point_data_parent.as_deref(), Some("Piece"));
            assert_eq!(parsed.cell_data_parent.as_deref(), Some("Piece"));
            assert_eq!(parsed.points_parent.as_deref(), Some("Piece"));
            assert_eq!(parsed.cells_parent.as_deref(), Some("Piece"));
            assert_eq!(parsed.piece_num_points, Some(6));
            assert_eq!(parsed.piece_num_cells, Some(2));
            if matches!(compression, VtuCompression::Zlib { .. }) {
                assert_eq!(
                    parsed.vtk_compressor.as_deref(),
                    Some("vtkZLibDataCompressor")
                );
            } else {
                assert_eq!(parsed.vtk_compressor, None);
            }

            // 2. Exact bit-for-bit f64 round-trip decode of Points, displacement, raw elem stress, raw GP stress.
            let (_, ncomp_disp, disp_b64) = &parsed.arrays[&("PointData".into(), "displacement".into())];
            assert_eq!(*ncomp_disp, 3);
            let decoded_disp = decode_vtk_f64_array(disp_b64, compression).unwrap();
            assert_eq!(decoded_disp.len(), disp_vals.len());
            for (got, expected) in decoded_disp.iter().zip(disp_vals.iter()) {
                assert_eq!(got.to_bits(), expected.to_bits(), "bit-exact f64 mismatch");
            }

            let (_, ncomp_pts, pts_b64) = &parsed.arrays[&("Points".into(), "Points".into())];
            assert_eq!(*ncomp_pts, 3);
            let decoded_pts = decode_vtk_f64_array(pts_b64, compression).unwrap();
            assert_eq!(decoded_pts.len(), 18);
            assert_eq!(decoded_pts[6], 2.0); // node 2 x = 2.0

            // 3. ExternalIdMap preserved in PointData (`external_node_id`) and CellData (`external_elem_id`, `property_id`).
            let (_, _, ext_node_b64) = &parsed.arrays[&("PointData".into(), "external_node_id".into())];
            assert_eq!(
                decode_vtk_i64_array(ext_node_b64, compression).unwrap(),
                vec![101, 102, 105, 201, 202, 205]
            );
            let (_, _, ext_elem_b64) = &parsed.arrays[&("CellData".into(), "external_elem_id".into())];
            assert_eq!(
                decode_vtk_i64_array(ext_elem_b64, compression).unwrap(),
                vec![5001, 5002]
            );
            let (_, _, prop_b64) = &parsed.arrays[&("CellData".into(), "property_id".into())];
            assert_eq!(
                decode_vtk_u32_array(prop_b64, compression).unwrap(),
                vec![10, 20]
            );
            let (_, _, types_b64) = &parsed.arrays[&("Cells".into(), "types".into())];
            assert_eq!(decode_vtk_u8_array(types_b64, compression).unwrap(), vec![9, 9]);

            // 4. Raw GaussPoint and ElementCenter arrays remain in CellData, completely untouched.
            let (_, _, raw_cell_b64) = &parsed.arrays[&("CellData".into(), "stress".into())];
            assert_eq!(
                decode_vtk_f64_array(raw_cell_b64, compression).unwrap(),
                elem_stress_vals
            );
            let (_, ncomp_gp, raw_gp_b64) = &parsed.arrays[&("CellData".into(), "stress_gp".into())];
            assert_eq!(*ncomp_gp, 24); // 4 GPs * 6 comps per Quad4 cell
            assert_eq!(
                decode_vtk_f64_array(raw_gp_b64, compression).unwrap(),
                gp_stress_vals
            );

            // 5. Per-property smoothed nodal fields in PointData preserve exact discontinuity at shared interface nodes 1 & 4!
            let (_, _, s10_b64) =
                &parsed.arrays[&("PointData".into(), "stress_smoothed_prop_10".into())];
            let (_, _, s20_b64) =
                &parsed.arrays[&("PointData".into(), "stress_smoothed_prop_20".into())];
            let s10 = decode_vtk_f64_array(s10_b64, compression).unwrap();
            let s20 = decode_vtk_f64_array(s20_b64, compression).unwrap();
            // Shared interface node 1: prop 10 has 100.0, prop 20 has 250.0 (NOT averaged to 175.0!)
            assert_eq!(s10[1 * 6], 100.0);
            assert_eq!(s20[1 * 6], 250.0);
            // Node 0 belongs only to prop 10; Node 2 belongs only to prop 20.
            assert_eq!(s10[0], 100.0);
            assert_eq!(s20[0], 0.0);
            assert_eq!(s10[2 * 6], 0.0);
            assert_eq!(s20[2 * 6], 250.0);

            // 6. Validate `.pvd` collection XML with quick-xml Reader.
            let pvd_xml = fs::read_to_string(sink.pvd_path()).unwrap();
            let mut pvd_reader = Reader::from_str(&pvd_xml);
            let mut dataset_entries: Vec<(String, String, String)> = Vec::new();
            loop {
                match pvd_reader.read_event().unwrap() {
                    XmlEvent::Empty(e) if e.name().as_ref() == "DataSet" => {
                        let mut ts = String::new();
                        let mut grp = String::new();
                        let mut file = String::new();
                        for attr in e.attributes().flatten() {
                            let k = attr.key.as_ref();
                            let v = attr.normalized_value(XmlVersion::default()).unwrap().into_owned();
                            match k {
                                "timestep" => ts = v,
                                "group" => grp = v,
                                "file" => file = v,
                                _ => {}
                            }
                        }
                        dataset_entries.push((ts, grp, file));
                    }
                    XmlEvent::Eof => break,
                    _ => {}
                }
            }
            assert_eq!(dataset_entries.len(), 2);
            assert!(dataset_entries.iter().any(|(ts, grp, f)| {
                ts == "0.5" && grp == "branch=main/subcase=1" && f == "vtu/main_sc1_step1.vtu"
            }));
            assert!(dataset_entries.iter().any(|(ts, grp, f)| {
                ts == "1" && grp == "branch=branch_b/subcase=2" && f == "vtu/branch_b_sc2_step1.vtu"
            }));

            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn csv_sink_exports_nodes_elements_gauss_and_history_with_external_ids() {
        let mesh = two_property_quad4_mesh();
        let dir = temp_test_dir("csv");
        let mut sink = CsvSink::new(mesh, &dir).unwrap();

        let disp = FieldBuffer::new_f64(
            "u",
            vec![6, 2],
            LocationTag::new(LOC_NODE),
            Some("mm".to_string()),
            vec![0.0, 0.0, 0.1, -0.02, 0.2, -0.04, 0.0, 0.01, 0.1, -0.01, 0.2, -0.03],
        )
        .unwrap();
        let vm = FieldBuffer::new_f64(
            "von_mises",
            vec![2],
            LocationTag::new(LOC_ELEMENT_CENTER),
            Some("MPa".to_string()),
            vec![110.5, 220.25],
        )
        .unwrap();
        let gp = FieldBuffer::new_f64(
            "sxx_gp",
            vec![8],
            LocationTag::new(LOC_GAUSS_POINT),
            Some("MPa".to_string()),
            vec![101.0, 102.0, 103.0, 104.0, 201.0, 202.0, 203.0, 204.0],
        )
        .unwrap();
        let strain_energy = FieldBuffer::new_f64(
            "total_strain_energy",
            vec![1],
            LocationTag::new(LOC_GLOBAL),
            Some("J".to_string()),
            vec![42.75],
        )
        .unwrap();

        sink.write_field(
            &ResultKey {
                branch_id: "main".into(),
                subcase_id: 1,
                step_id: 0,
                location: LocationTag::new(LOC_NODE),
            },
            &disp,
        )
        .unwrap();
        sink.write_field(
            &ResultKey {
                branch_id: "main".into(),
                subcase_id: 1,
                step_id: 0,
                location: LocationTag::new(LOC_ELEMENT_CENTER),
            },
            &vm,
        )
        .unwrap();
        sink.write_field(
            &ResultKey {
                branch_id: "main".into(),
                subcase_id: 1,
                step_id: 0,
                location: LocationTag::new(LOC_GAUSS_POINT),
            },
            &gp,
        )
        .unwrap();
        sink.write_field(
            &ResultKey {
                branch_id: "main".into(),
                subcase_id: 1,
                step_id: 0,
                location: LocationTag::new(LOC_GLOBAL),
            },
            &strain_energy,
        )
        .unwrap();
        sink.flush().unwrap();

        assert_eq!(sink.written_files().len(), 4);

        let nodes_csv = fs::read_to_string(dir.join("main_sc1_step0_nodes.csv")).unwrap();
        let node_lines: Vec<&str> = nodes_csv.lines().collect();
        assert_eq!(node_lines[0], "external_node_id,x,y,z,u_0,u_1");
        assert!(node_lines[1].starts_with("101,0,0,0,0,0"));
        assert!(node_lines.iter().any(|l| l.starts_with("205,2,1,0,0.2,-0.03")));

        let elems_csv = fs::read_to_string(dir.join("main_sc1_step0_elements.csv")).unwrap();
        let elem_lines: Vec<&str> = elems_csv.lines().collect();
        assert_eq!(elem_lines[0], "external_elem_id,property_id,cell_type,von_mises");
        assert_eq!(elem_lines[1], "5001,10,Quad4,110.5");
        assert_eq!(elem_lines[2], "5002,20,Quad4,220.25");

        let gauss_csv = fs::read_to_string(dir.join("main_sc1_step0_gauss.csv")).unwrap();
        let gp_lines: Vec<&str> = gauss_csv.lines().collect();
        assert_eq!(gp_lines[0], "external_elem_id,property_id,gp_index,sxx_gp");
        assert_eq!(gp_lines.len(), 9);
        assert_eq!(gp_lines[1], "5001,10,0,101");
        assert_eq!(gp_lines[5], "5002,20,0,201");

        let hist_csv = fs::read_to_string(dir.join("history.csv")).unwrap();
        assert!(hist_csv.contains("main,1,0,Global,total_strain_energy,0,0,42.75"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn memory_probe_captures_snapshots_and_computes_exact_stats_with_external_ids() {
        let mesh = two_property_quad4_mesh();
        let mut probe = MemoryProbeSink::with_external_ids(mesh.external_ids.clone());

        let disp = FieldBuffer::new_f64(
            "u",
            vec![6, 2],
            LocationTag::new(LOC_NODE),
            Some("mm".to_string()),
            vec![
                0.0, 0.0, // node 0 -> ext 101
                1.0, -2.0, // node 1 -> ext 102
                3.0, -4.0, // node 2 -> ext 105 (max = 3.0 at comp 0, min = -4.0 at comp 1)
                0.0, 0.0, // node 3 -> ext 201
                0.0, 0.0, // node 4 -> ext 202
                0.0, 0.0, // node 5 -> ext 205
            ],
        )
        .unwrap();

        let key = ResultKey {
            branch_id: "trial_7".into(),
            subcase_id: 2,
            step_id: 3,
            location: LocationTag::new(LOC_NODE),
        };
        probe.write_field(&key, &disp).unwrap();

        assert_eq!(probe.len(), 1);
        let snap = probe.step_snapshot("trial_7", 2, 3).expect("step snapshot");
        assert!(snap.get(&LocationTag::new(LOC_NODE), "u").is_some());

        let stats = probe.stats(&key, "u").unwrap();
        assert_eq!(stats.count, 12);
        assert_eq!(stats.num_components, 2);
        assert_eq!(stats.min, -4.0);
        assert_eq!(stats.max, 3.0);
        assert!((stats.mean - (-2.0 / 12.0)).abs() < 1e-14);
        assert!((stats.l2_norm - (1.0 + 4.0 + 9.0 + 16.0_f64).sqrt()).abs() < 1e-14);
        assert_eq!(stats.max_location.tuple_index, 2);
        assert_eq!(stats.max_location.component, 0);
        assert_eq!(stats.max_location.external_id, Some(105));
        assert_eq!(stats.max_abs_location.tuple_index, 2);
        assert_eq!(stats.max_abs_location.component, 1);
        assert_eq!(stats.max_abs_location.external_id, Some(105));
        assert_eq!(stats.min_location.external_id, Some(105));

        // Non-finite field must fail stats computation.
        let bad = FieldBuffer::new_f64(
            "bad",
            vec![2],
            LocationTag::new(LOC_GLOBAL),
            None,
            vec![1.0, f64::NAN],
        )
        .unwrap();
        assert!(compute_field_stats(&bad, &LocationTag::new(LOC_GLOBAL), None).is_err());
    }

    #[test]
    fn jsonl_event_sink_writes_events_summary_and_renders_self_contained_html_dashboard() {
        let dir = temp_test_dir("events_html");
        let sink = JsonlEventSink::new(&dir).unwrap();

        sink.emit(Event {
            seq: 1,
            timestamp_ms: 100,
            source: "session".into(),
            kind: EventKind::Branch {
                branch_id: "root".into(),
                parent_id: None,
                status: "active".into(),
            },
        });
        sink.emit(Event {
            seq: 2,
            timestamp_ms: 120,
            source: "session".into(),
            kind: EventKind::Branch {
                branch_id: "fork_a".into(),
                parent_id: Some("root".into()),
                status: "converged".into(),
            },
        });
        sink.emit(Event {
            seq: 3,
            timestamp_ms: 150,
            source: "solver.newton".into(),
            kind: EventKind::Progress {
                stage: "SOL 106".into(),
                current: 4,
                total: Some(5),
                message: Some("Increment <4>".into()),
            },
        });
        for (i, res) in [1.0, 1e-2, 1e-5, 1e-11].iter().enumerate() {
            sink.emit(Event {
                seq: 4 + i as u64,
                timestamp_ms: 200 + (i as u64) * 10,
                source: "solver.newton".into(),
                kind: EventKind::Metric {
                    name: "newton.residual".into(),
                    value: *res,
                    unit: None,
                    tags: BTreeMap::new(),
                },
            });
        }
        sink.emit(Event {
            seq: 8,
            timestamp_ms: 260,
            source: "fem.assemble".into(),
            kind: EventKind::Timing {
                name: "assemble_k".into(),
                duration_ms: 14.25,
            },
        });
        sink.emit(Event {
            seq: 9,
            timestamp_ms: 280,
            source: "solver.faer_llt".into(),
            kind: EventKind::Timing {
                name: "factorize".into(),
                duration_ms: 8.5,
            },
        });
        sink.emit(Event {
            seq: 10,
            timestamp_ms: 300,
            source: "equilibrium".into(),
            kind: EventKind::Custom {
                kind: "equilibrium".into(),
                payload: json!({
                    "passed": true,
                    "force_error": 1.2e-14,
                    "moment_error": 3.4e-14,
                    "tolerance": 1e-11
                }),
            },
        });
        sink.emit(Event {
            seq: 11,
            timestamp_ms: 310,
            source: "verifier".into(),
            kind: EventKind::Failure {
                error: DiagnosticError::new("kits.fem", "WARNING_SAMPLE", "Sample <diag>"),
            },
        });

        sink.flush().unwrap();

        let reloaded_events = read_events_jsonl(sink.events_path()).unwrap();
        assert_eq!(reloaded_events.len(), 11);

        let summary_raw = fs::read_to_string(sink.summary_path()).unwrap();
        let summary: RunSummary = serde_json::from_str(&summary_raw).unwrap();
        assert_eq!(summary.total_events, 11);
        assert_eq!(summary.equilibrium.passed, Some(true));
        assert_eq!(summary.residual_history.len(), 4);
        assert_eq!(summary.branches.len(), 2);
        assert_eq!(summary.timings["assemble_k"].total_ms, 14.25);
        assert_eq!(summary.peak_metrics["newton.residual"].min, 1e-11);
        assert_eq!(summary.peak_metrics["newton.residual"].max, 1.0);
        assert_eq!(summary.failures.len(), 1);

        let html_path = dir.join("dashboard.html");
        write_static_dashboard_html(&dir, &html_path).unwrap();
        let html = fs::read_to_string(&html_path).unwrap();

        // Self-contained HTML checks: zero external scripts/links, inline SVG curve, traffic light, branch tree, timings, escaping.
        assert!(html.contains("<!DOCTYPE html>"));
        assert!(!html.contains("http://") && !html.contains("https://"));
        assert!(html.contains("<svg "));
        assert!(html.contains("<polyline "));
        assert!(html.contains("data-equilibrium=\"PASS\""));
        assert!(html.contains("fork_a"));
        assert!(html.contains("assemble_k"));
        assert!(html.contains("Increment &lt;4&gt;"));
        assert!(html.contains("Sample &lt;diag&gt;"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn directory_checkpoint_store_lossless_roundtrip_and_corruption_detection() {
        let dir = temp_test_dir("checkpoint");
        let store = DirectoryCheckpointStore::new(&dir).unwrap();

        // Include tricky IEEE-754 bit patterns: -0.0, subnormal, PI, negative large, exact integers.
        let special_f64 = vec![
            0.0_f64,
            -0.0_f64,
            f64::MIN_POSITIVE * 0.5, // subnormal
            std::f64::consts::PI,
            -1.7976931348623157e100,
            1e-300,
        ];
        let buf_f64 = FieldBuffer::new_f64(
            "state_vars",
            vec![2, 3],
            LocationTag::new(LOC_GAUSS_POINT),
            Some("MPa".to_string()),
            special_f64.clone(),
        )
        .unwrap();
        let buf_idx = FieldBuffer::new_usize(
            "active_elems",
            vec![4],
            LocationTag::new(LOC_ELEMENT_CENTER),
            None,
            vec![0, 7, 42, 999999],
        )
        .unwrap();

        let versions = VersionChain::new().bump_numeric();
        let mut bundle = CheckpointBundle::new(
            SnapshotId(42),
            Some(SnapshotId(41)),
            "branch_opt_1",
            "converged step 3",
            vec![buf_f64, buf_idx],
        );
        bundle.metadata.versions = Some(versions);
        bundle.metadata.retention = RetentionPolicy::Pinned;
        bundle.metadata.created_at_ms = 1_700_000_000_000;
        bundle
            .metadata
            .tags
            .insert("case".to_string(), "kirsch".to_string());

        store.save(&bundle).unwrap();
        assert!(store.exists(SnapshotId(42)));
        assert_eq!(store.list().unwrap(), vec![SnapshotId(42)]);

        let reloaded = store.load(SnapshotId(42)).unwrap();
        assert_eq!(reloaded.metadata.snapshot_id, SnapshotId(42));
        assert_eq!(reloaded.metadata.parent_id, Some(SnapshotId(41)));
        assert_eq!(reloaded.metadata.branch_id, "branch_opt_1");
        assert_eq!(reloaded.metadata.versions, Some(versions));
        assert_eq!(reloaded.metadata.retention, RetentionPolicy::Pinned);
        assert_eq!(reloaded.metadata.tags.get("case").map(String::as_str), Some("kirsch"));
        assert_eq!(reloaded.buffers.len(), 2);

        // Verify bit-for-bit f64 identity (including -0.0 sign bit and subnormal!).
        let got_f64 = reloaded.buffers[0].as_f64_slice().unwrap();
        assert_eq!(got_f64.len(), special_f64.len());
        for (a, b) in got_f64.iter().zip(special_f64.iter()) {
            assert_eq!(a.to_bits(), b.to_bits());
        }
        assert_eq!(reloaded.buffers[0].meta().shape, vec![2, 3]);
        assert_eq!(reloaded.buffers[0].meta().units.as_deref(), Some("MPa"));
        assert_eq!(
            reloaded.buffers[1].as_usize_slice().unwrap(),
            &[0, 7, 42, 999999]
        );

        // Flip 1 byte in binary buffer file -> checksum verification MUST catch corruption.
        let bin_file = store
            .snapshot_dir(SnapshotId(42))
            .join(&reloaded.metadata.buffers[0].file_name);
        let mut raw = fs::read(&bin_file).unwrap();
        raw[0] ^= 0x01;
        fs::write(&bin_file, raw).unwrap();
        let err = store.load(SnapshotId(42)).unwrap_err();
        assert_eq!(err.code.as_str(), "CHECKPOINT_CORRUPT");

        // Missing snapshot -> CHECKPOINT_NOT_FOUND.
        let missing = store.load(SnapshotId(999)).unwrap_err();
        assert_eq!(missing.code.as_str(), "CHECKPOINT_NOT_FOUND");

        // Delete works cleanly.
        store.delete(SnapshotId(42)).unwrap();
        assert!(!store.exists(SnapshotId(42)));
        assert!(store.list().unwrap().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vtu_sink_handles_builtin_quad4_grid_and_global_field_data() {
        let mesh = generate_quad4_grid(2.0, 1.0, 2, 1, PropertyId(1)).unwrap();
        let dir = temp_test_dir("vtu_builtin");
        let mut sink = VtuPvdSink::new(mesh, VtuPvdConfig::new(&dir)).unwrap();
        let g = FieldBuffer::new_f64(
            "load_factor",
            vec![1],
            LocationTag::new(LOC_GLOBAL),
            None,
            vec![0.75],
        )
        .unwrap();
        sink.write_field(
            &ResultKey {
                branch_id: "main".into(),
                subcase_id: 1,
                step_id: 2,
                location: LocationTag::new(LOC_GLOBAL),
            },
            &g,
        )
        .unwrap();
        sink.flush().unwrap();
        let xml = fs::read_to_string(&sink.written_entries()[0].full_path).unwrap();
        let parsed = parse_vtu_with_quick_xml(&xml);
        let (_, _, b64) = &parsed.arrays[&("FieldData".into(), "load_factor".into())];
        assert_eq!(
            decode_vtk_f64_array(b64, VtuCompression::default()).unwrap(),
            vec![0.75]
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn vtu_keeps_mixed_topology_gauss_points_in_field_data_and_handles_same_name_order_independently() {
        let mesh = two_property_quad4_mesh();
        let dir = temp_test_dir("vtu_edge_cases");
        let mut sink = VtuPvdSink::new(mesh, VtuPvdConfig::new(&dir)).unwrap();

        // 5 Gauss points x 6 components = 30 floats across 2 cells (5 % 2 != 0, even though 30 % 2 == 0).
        // MUST be placed in <FieldData> intact rather than splitting tensors across cells!
        let mixed_gp_vals: Vec<f64> = (0..30).map(|i| (i as f64) * 0.5).collect();
        let mixed_gp = FieldBuffer::new_f64(
            "mixed_gp_stress",
            vec![5, 6],
            LocationTag::new(LOC_GAUSS_POINT),
            Some("MPa".to_string()),
            mixed_gp_vals.clone(),
        )
        .unwrap();

        // Write GaussPoint "stress" FIRST, then ElementCenter "stress" SECOND -> order-independent separation!
        let gp_same_name = FieldBuffer::new_f64(
            "stress",
            vec![8, 6],
            LocationTag::new(LOC_GAUSS_POINT),
            None,
            (0..48).map(|i| i as f64).collect(),
        )
        .unwrap();
        let ec_same_name = FieldBuffer::new_f64(
            "stress",
            vec![2, 6],
            LocationTag::new(LOC_ELEMENT_CENTER),
            None,
            vec![10.0; 12],
        )
        .unwrap();

        sink.write_field(
            &ResultKey {
                branch_id: "main".into(),
                subcase_id: 1,
                step_id: 0,
                location: LocationTag::new(LOC_GAUSS_POINT),
            },
            &mixed_gp,
        )
        .unwrap();
        sink.write_field(
            &ResultKey {
                branch_id: "main".into(),
                subcase_id: 1,
                step_id: 0,
                location: LocationTag::new(LOC_GAUSS_POINT),
            },
            &gp_same_name,
        )
        .unwrap();
        sink.write_field(
            &ResultKey {
                branch_id: "main".into(),
                subcase_id: 1,
                step_id: 0,
                location: LocationTag::new(LOC_ELEMENT_CENTER),
            },
            &ec_same_name,
        )
        .unwrap();
        sink.flush().unwrap();

        let xml = fs::read_to_string(&sink.written_entries()[0].full_path).unwrap();
        let parsed = parse_vtu_with_quick_xml(&xml);

        // Mixed-topology GP tensor array must be in FieldData with ncomp=6, NOT in CellData!
        assert!(!parsed
            .arrays
            .contains_key(&("CellData".into(), "mixed_gp_stress".into())));
        let (_, ncomp_mixed, mixed_b64) =
            &parsed.arrays[&("FieldData".into(), "mixed_gp_stress".into())];
        assert_eq!(*ncomp_mixed, 6);
        assert_eq!(
            decode_vtk_f64_array(mixed_b64, VtuCompression::default()).unwrap(),
            mixed_gp_vals
        );

        // Order-independent collision avoidance between ElementCenter "stress" and GaussPoint "stress".
        assert!(parsed.arrays.contains_key(&("CellData".into(), "stress".into())));
        assert!(parsed
            .arrays
            .contains_key(&("CellData".into(), "gauss_raw__stress".into())));

        // Empty-byte VTK binary codecs round-trip cleanly.
        let empty_raw = encode_vtk_binary_uncompressed(&[]).unwrap();
        assert!(decode_vtk_binary_uncompressed(&empty_raw).unwrap().is_empty());
        let empty_zlib = encode_vtk_binary_zlib(&[], 6, 64).unwrap();
        assert!(decode_vtk_binary_zlib(&empty_zlib).unwrap().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }
}
