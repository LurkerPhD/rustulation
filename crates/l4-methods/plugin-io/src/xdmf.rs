//! High-performance pure-Rust Binary Heavy-Data + XDMF 3.0 Temporal Collection
//! result sink (`io.xdmf_binary`, Track B3).
//!
//! ## Architecture & Performance Guarantees
//! - Zero external C library dependencies (`libhdf5-dev` is NOT required; works identically
//!   under `--no-default-features`).
//! - Writes raw contiguous IEEE-754 little-endian `f64` and `i32`/`i64` binary payloads to
//!   `<collection_name>.bin` aligned to 8-byte boundaries so ParaView / VisIt / `mmap`
//!   consumers stream heavy field arrays at raw NVMe speed without Base64/XML bloat.
//! - Mesh `<Topology>` and `<Geometry>` (plus optional `external_node_id`, `external_elem_id`,
//!   and `property_id`) are written ONCE at the head of `.bin` and shared across every temporal
//!   step via exact byte `Seek` offsets.
//! - Multi-step temporal frames (`SOL 106` / transient stepping) append raw binary field slices
//!   directly to `.bin` in **O(1)** without retaining heavy arrays in RAM.
//! - Supports all 11 `CellType` topologies in `fem_ir::mesh` (`Line2`, `Tri3`,
//!   `Quad4`, `Quad8`, `Tet4`, `Tet10`, `Hex8`, `Hex20`, `Wedge6`, `Wedge15`, `Pyramid5`) in
//!   both homogeneous and `TopologyType="Mixed"` meshes.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use kernel::data_plane::{DType, DeviceKind, FieldBuffer, LocationTag};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::diagnostics::{
    LOC_ELEMENT_CENTER, LOC_ELEMENT_CORNER, LOC_GAUSS_POINT, LOC_GLOBAL, LOC_NODE,
};
use fem_ir::mesh::{CellType, ElemId, MeshIR, NodeId, PropertyId};
use fem_ir::solver::{ResultKey, ResultSink};
use quick_xml::events::{BytesDecl, BytesEnd, BytesStart, BytesText, Event as XmlEvent};
use quick_xml::Writer;
use serde::{Deserialize, Serialize};

use crate::error::{codec_err, fs_err, invalid_field_err, sanitize_filename_component, xml_err};
use crate::vtu::{
    infer_tuples_and_components, smooth_element_field_per_property, DatasetKey, LOC_NODE_SMOOTHED,
};

/// Plugin identifier for the pure-Rust XDMF 3.0 + raw binary heavy-data result sink.
pub const IO_XDMF_PLUGIN_ID: &str = "io.xdmf_binary";

/// Exact XDMF 3.0 topology specification for a [`CellType`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct XdmfTopologySpec {
    /// Homogeneous XDMF 3.0 `TopologyType` attribute name.
    pub topology_type: &'static str,
    /// XDMF `Mixed` topology numeric cell-type ID.
    pub mixed_id: i32,
    /// Number of nodes per element.
    pub nodes_per_element: usize,
    /// True for variable-length XDMF primitives (`Polyline`) that encode `[id, count, n0, ...]`
    /// in `TopologyType="Mixed"` streams.
    pub mixed_needs_node_count: bool,
}

/// Returns the canonical XDMF 3.0 topology descriptor for every [`CellType`].
pub const fn xdmf_topology_spec(cell_type: CellType) -> XdmfTopologySpec {
    match cell_type {
        CellType::Line2 => XdmfTopologySpec {
            topology_type: "Polyline",
            mixed_id: 0x2,
            nodes_per_element: 2,
            mixed_needs_node_count: true,
        },
        CellType::Tri3 => XdmfTopologySpec {
            topology_type: "Triangle",
            mixed_id: 0x4,
            nodes_per_element: 3,
            mixed_needs_node_count: false,
        },
        CellType::Tri6 => XdmfTopologySpec {
            topology_type: "Triangle_6",
            mixed_id: 0x24,
            nodes_per_element: 6,
            mixed_needs_node_count: false,
        },
        CellType::Quad4 => XdmfTopologySpec {
            topology_type: "Quadrilateral",
            mixed_id: 0x5,
            nodes_per_element: 4,
            mixed_needs_node_count: false,
        },
        CellType::Quad8 => XdmfTopologySpec {
            topology_type: "Quadrilateral_8",
            mixed_id: 0x25,
            nodes_per_element: 8,
            mixed_needs_node_count: false,
        },
        CellType::Tet4 => XdmfTopologySpec {
            topology_type: "Tetrahedron",
            mixed_id: 0x6,
            nodes_per_element: 4,
            mixed_needs_node_count: false,
        },
        CellType::Tet10 => XdmfTopologySpec {
            topology_type: "Tetrahedron_10",
            mixed_id: 0x26,
            nodes_per_element: 10,
            mixed_needs_node_count: false,
        },
        CellType::Hex8 => XdmfTopologySpec {
            topology_type: "Hexahedron",
            mixed_id: 0x9,
            nodes_per_element: 8,
            mixed_needs_node_count: false,
        },
        CellType::Hex20 => XdmfTopologySpec {
            topology_type: "Hexahedron_20",
            mixed_id: 0x29,
            nodes_per_element: 20,
            mixed_needs_node_count: false,
        },
        CellType::Wedge6 => XdmfTopologySpec {
            topology_type: "Wedge",
            mixed_id: 0x8,
            nodes_per_element: 6,
            mixed_needs_node_count: false,
        },
        CellType::Wedge15 => XdmfTopologySpec {
            topology_type: "Wedge_15",
            mixed_id: 0x28,
            nodes_per_element: 15,
            mixed_needs_node_count: false,
        },
        CellType::Pyramid5 => XdmfTopologySpec {
            topology_type: "Pyramid",
            mixed_id: 0x7,
            nodes_per_element: 5,
            mixed_needs_node_count: false,
        },
    }
}

/// Configuration for [`XdmfSink`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XdmfConfig {
    pub output_dir: PathBuf,
    pub collection_name: String,
    pub include_external_ids: bool,
    pub write_manifest_sidecar: bool,
}

impl XdmfConfig {
    pub fn new(output_dir: impl Into<PathBuf>) -> Self {
        Self {
            output_dir: output_dir.into(),
            collection_name: "results".to_string(),
            include_external_ids: true,
            write_manifest_sidecar: true,
        }
    }
}

/// Binary layout metadata for one field attribute written to the heavy `.bin` file.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XdmfFieldRecord {
    pub name: String,
    pub location: String,
    pub center: String,
    pub attribute_type: String,
    pub number_type: String,
    pub precision: usize,
    pub dimensions: Vec<usize>,
    pub seek_offset: u64,
    pub byte_len: u64,
    pub num_values: usize,
}

/// Temporal step entry recorded in [`XdmfExportReport`] and the JSON manifest sidecar.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XdmfStepManifest {
    pub branch_id: String,
    pub subcase_id: u32,
    pub step_id: u32,
    pub timestep: f64,
    pub grid_name: String,
    pub fields: Vec<XdmfFieldRecord>,
}

/// Summary report and offset index for an [`XdmfSink`] export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct XdmfExportReport {
    pub xmf_path: PathBuf,
    pub bin_path: PathBuf,
    pub manifest_path: PathBuf,
    pub num_steps: usize,
    pub total_binary_bytes: u64,
    pub fields_written: usize,
    pub topology_type: String,
    pub topology_seek: u64,
    pub topology_dimensions: Vec<usize>,
    pub geometry_seek: u64,
    pub num_nodes: usize,
    pub num_elements: usize,
    pub steps: Vec<XdmfStepManifest>,
}

#[derive(Debug, Clone)]
struct MeshBinaryHeader {
    topology_type: String,
    topology_nodes_per_element: Option<usize>,
    topology_dimensions: Vec<usize>,
    topology_seek: u64,
    geometry_seek: u64,
    property_id_attr: XdmfFieldRecord,
    external_node_id_attr: Option<XdmfFieldRecord>,
    external_elem_id_attr: Option<XdmfFieldRecord>,
}

#[derive(Debug)]
struct BinaryWriterState {
    writer: BufWriter<File>,
    offset: u64,
}

impl BinaryWriterState {
    fn create(path: &Path) -> KernelResult<Self> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| fs_err(parent.display().to_string(), e))?;
        }
        let file = File::create(path).map_err(|e| fs_err(path.display().to_string(), e))?;
        Ok(Self {
            writer: BufWriter::with_capacity(256 * 1024, file),
            offset: 0,
        })
    }

    /// Pads the stream to an `align`-byte boundary (power of 2) for zero-copy `mmap` safety.
    fn align_to(&mut self, align: u64, path: &Path) -> KernelResult<()> {
        debug_assert!(align.is_power_of_two());
        let rem = self.offset & (align - 1);
        if rem != 0 {
            let pad = (align - rem) as usize;
            let zeros = [0u8; 8];
            self.writer
                .write_all(&zeros[..pad])
                .map_err(|e| fs_err(path.display().to_string(), e))?;
            self.offset = self
                .offset
                .checked_add(pad as u64)
                .ok_or_else(|| codec_err("XDMF binary file byte offset overflow"))?;
        }
        Ok(())
    }

    fn append_f64_slice(&mut self, values: &[f64], path: &Path) -> KernelResult<(u64, u64)> {
        self.align_to(8, path)?;
        let seek = self.offset;
        for &v in values {
            self.writer
                .write_all(&v.to_le_bytes())
                .map_err(|e| fs_err(path.display().to_string(), e))?;
        }
        let byte_len = (values.len() as u64)
            .checked_mul(8)
            .ok_or_else(|| codec_err("XDMF f64 byte length overflow"))?;
        self.offset = self
            .offset
            .checked_add(byte_len)
            .ok_or_else(|| codec_err("XDMF binary offset overflow"))?;
        Ok((seek, byte_len))
    }

    fn append_i32_slice(&mut self, values: &[i32], path: &Path) -> KernelResult<(u64, u64)> {
        self.align_to(4, path)?;
        let seek = self.offset;
        for &v in values {
            self.writer
                .write_all(&v.to_le_bytes())
                .map_err(|e| fs_err(path.display().to_string(), e))?;
        }
        let byte_len = (values.len() as u64)
            .checked_mul(4)
            .ok_or_else(|| codec_err("XDMF i32 byte length overflow"))?;
        self.offset = self
            .offset
            .checked_add(byte_len)
            .ok_or_else(|| codec_err("XDMF binary offset overflow"))?;
        Ok((seek, byte_len))
    }

    fn append_i64_slice(&mut self, values: &[i64], path: &Path) -> KernelResult<(u64, u64)> {
        self.align_to(8, path)?;
        let seek = self.offset;
        for &v in values {
            self.writer
                .write_all(&v.to_le_bytes())
                .map_err(|e| fs_err(path.display().to_string(), e))?;
        }
        let byte_len = (values.len() as u64)
            .checked_mul(8)
            .ok_or_else(|| codec_err("XDMF i64 byte length overflow"))?;
        self.offset = self
            .offset
            .checked_add(byte_len)
            .ok_or_else(|| codec_err("XDMF binary offset overflow"))?;
        Ok((seek, byte_len))
    }

    fn flush(&mut self, path: &Path) -> KernelResult<()> {
        self.writer
            .flush()
            .map_err(|e| fs_err(path.display().to_string(), e))
    }
}

struct OrderedElem {
    elem_id: ElemId,
    property_id: PropertyId,
    cell_type: CellType,
    nodes: Vec<NodeId>,
}

/// High-performance pure-Rust XDMF 3.0 + raw binary heavy-data result sink (`io.xdmf_binary`).
///
/// Streams heavy `FieldBuffer` arrays directly to `<collection_name>.bin` in O(1) append
/// without buffering field data in RAM, then writes `<collection_name>.xmf` and an optional
/// `<collection_name>.xdmf.json` manifest sidecar on `flush()`.
#[derive(Debug)]
pub struct XdmfSink {
    config: XdmfConfig,
    mesh: MeshIR,
    xmf_path: PathBuf,
    bin_path: PathBuf,
    bin_filename: String,
    manifest_path: PathBuf,
    mesh_header: MeshBinaryHeader,
    bin_state: Mutex<BinaryWriterState>,
    steps: BTreeMap<DatasetKey, BTreeMap<String, XdmfFieldRecord>>,
    step_timesteps: BTreeMap<DatasetKey, f64>,
    fields_written: usize,
}

impl XdmfSink {
    /// Creates a new `XdmfSink`, validates `mesh`, creates `<output_dir>`, and writes the
    /// shared binary mesh topology + geometry header once at the start of `.bin`.
    pub fn new(mesh: MeshIR, config: XdmfConfig) -> KernelResult<Self> {
        mesh.validate()?;
        fs::create_dir_all(&config.output_dir)
            .map_err(|e| fs_err(config.output_dir.display().to_string(), e))?;

        let base = sanitize_filename_component(&config.collection_name);
        let xmf_path = config.output_dir.join(format!("{base}.xmf"));
        let bin_filename = format!("{base}.bin");
        let bin_path = config.output_dir.join(&bin_filename);
        let manifest_path = config.output_dir.join(format!("{base}.xdmf.json"));

        let mut bin_state = BinaryWriterState::create(&bin_path)?;
        let mesh_header = write_mesh_binary_header(
            &mesh,
            config.include_external_ids,
            &mut bin_state,
            &bin_path,
        )?;
        bin_state.flush(&bin_path)?;

        Ok(Self {
            config,
            mesh,
            xmf_path,
            bin_path,
            bin_filename,
            manifest_path,
            mesh_header,
            bin_state: Mutex::new(bin_state),
            steps: BTreeMap::new(),
            step_timesteps: BTreeMap::new(),
            fields_written: 0,
        })
    }

    pub fn config(&self) -> &XdmfConfig {
        &self.config
    }

    pub fn mesh(&self) -> &MeshIR {
        &self.mesh
    }

    pub fn xmf_path(&self) -> &Path {
        &self.xmf_path
    }

    pub fn bin_path(&self) -> &Path {
        &self.bin_path
    }

    pub fn manifest_path(&self) -> &Path {
        &self.manifest_path
    }

    /// Sets the physical `<Time Value="..."/>` for a given `(branch_id, subcase_id, step_id)`.
    pub fn set_timestep(
        &mut self,
        branch_id: impl Into<String>,
        subcase_id: u32,
        step_id: u32,
        timestep: f64,
    ) {
        self.step_timesteps.insert(
            DatasetKey {
                branch_id: branch_id.into(),
                subcase_id,
                step_id,
            },
            timestep,
        );
    }

    /// Computes and appends per-property smoothed nodal fields derived from an `ElementCenter`
    /// field without averaging across `PropertyId` material boundaries.
    pub fn write_per_property_smoothed(
        &mut self,
        branch_id: impl Into<String>,
        subcase_id: u32,
        step_id: u32,
        elem_field: &FieldBuffer,
    ) -> KernelResult<()> {
        let smoothed = smooth_element_field_per_property(&self.mesh, elem_field)?;
        let branch = branch_id.into();
        for (prop_id, entry) in smoothed {
            let key = ResultKey {
                branch_id: branch.clone(),
                subcase_id,
                step_id,
                location: LocationTag::new(format!("{LOC_NODE_SMOOTHED}:prop_{}", prop_id.0)),
            };
            self.write_field(&key, &entry.field)?;
            self.write_field(&key, &entry.valid_node_mask)?;
        }
        Ok(())
    }

    /// Returns a snapshot [`XdmfExportReport`] describing all written steps, fields, and
    /// byte `Seek` offsets.
    pub fn report(&self) -> XdmfExportReport {
        let total_binary_bytes = self
            .bin_state
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .offset;

        let mut steps = Vec::with_capacity(self.steps.len());
        for (dkey, field_map) in &self.steps {
            let timestep = self
                .step_timesteps
                .get(dkey)
                .copied()
                .unwrap_or(f64::from(dkey.step_id));
            let grid_name = format!(
                "{}_sc{}_step{}",
                sanitize_filename_component(&dkey.branch_id),
                dkey.subcase_id,
                dkey.step_id
            );
            steps.push(XdmfStepManifest {
                branch_id: dkey.branch_id.clone(),
                subcase_id: dkey.subcase_id,
                step_id: dkey.step_id,
                timestep,
                grid_name,
                fields: field_map.values().cloned().collect(),
            });
        }

        XdmfExportReport {
            xmf_path: self.xmf_path.clone(),
            bin_path: self.bin_path.clone(),
            manifest_path: self.manifest_path.clone(),
            num_steps: steps.len(),
            total_binary_bytes,
            fields_written: self.fields_written,
            topology_type: self.mesh_header.topology_type.clone(),
            topology_seek: self.mesh_header.topology_seek,
            topology_dimensions: self.mesh_header.topology_dimensions.clone(),
            geometry_seek: self.mesh_header.geometry_seek,
            num_nodes: self.mesh.num_nodes(),
            num_elements: self.mesh.num_elements(),
            steps,
        }
    }

    fn render_xmf_bytes(&self, report: &XdmfExportReport) -> KernelResult<Vec<u8>> {
        let mut writer = Writer::new_with_indent(Vec::new(), ' ', 2);
        writer
            .write_event(XmlEvent::Decl(BytesDecl::new("1.0", Some("UTF-8"), None)))
            .map_err(|e| xml_err(e.to_string()))?;

        // <Xdmf Version="3.0">
        let mut xdmf_root = BytesStart::new("Xdmf");
        xdmf_root.push_attribute(("Version", "3.0"));
        writer
            .write_event(XmlEvent::Start(xdmf_root))
            .map_err(|e| xml_err(e.to_string()))?;

        // <Domain>
        writer
            .write_event(XmlEvent::Start(BytesStart::new("Domain")))
            .map_err(|e| xml_err(e.to_string()))?;

        // <Grid Name="..." GridType="Collection" CollectionType="Temporal">
        let mut collection = BytesStart::new("Grid");
        collection.push_attribute(("Name", self.config.collection_name.as_str()));
        collection.push_attribute(("GridType", "Collection"));
        collection.push_attribute(("CollectionType", "Temporal"));
        writer
            .write_event(XmlEvent::Start(collection))
            .map_err(|e| xml_err(e.to_string()))?;

        // Emit a geometry-only grid if flushed before any field was written.
        if report.steps.is_empty() {
            self.write_uniform_grid(&mut writer, "mesh_initial", 0.0, &[])?;
        } else {
            for step in &report.steps {
                self.write_uniform_grid(&mut writer, &step.grid_name, step.timestep, &step.fields)?;
            }
        }

        // </Grid> (Temporal Collection)
        writer
            .write_event(XmlEvent::End(BytesEnd::new("Grid")))
            .map_err(|e| xml_err(e.to_string()))?;
        // </Domain>
        writer
            .write_event(XmlEvent::End(BytesEnd::new("Domain")))
            .map_err(|e| xml_err(e.to_string()))?;
        // </Xdmf>
        writer
            .write_event(XmlEvent::End(BytesEnd::new("Xdmf")))
            .map_err(|e| xml_err(e.to_string()))?;

        Ok(writer.into_inner())
    }

    fn write_uniform_grid(
        &self,
        writer: &mut Writer<Vec<u8>>,
        grid_name: &str,
        timestep: f64,
        fields: &[XdmfFieldRecord],
    ) -> KernelResult<()> {
        let mut grid = BytesStart::new("Grid");
        grid.push_attribute(("Name", grid_name));
        grid.push_attribute(("GridType", "Uniform"));
        writer
            .write_event(XmlEvent::Start(grid))
            .map_err(|e| xml_err(e.to_string()))?;

        // <Time Value="..."/>
        let mut time_el = BytesStart::new("Time");
        let ts_str = format!("{timestep}");
        time_el.push_attribute(("Value", ts_str.as_str()));
        writer
            .write_event(XmlEvent::Empty(time_el))
            .map_err(|e| xml_err(e.to_string()))?;

        // <Topology ...>
        let mut topo = BytesStart::new("Topology");
        topo.push_attribute(("TopologyType", self.mesh_header.topology_type.as_str()));
        let num_elems_s = self.mesh.num_elements().to_string();
        topo.push_attribute(("NumberOfElements", num_elems_s.as_str()));
        let npe_s;
        if let Some(npe) = self.mesh_header.topology_nodes_per_element {
            npe_s = npe.to_string();
            topo.push_attribute(("NodesPerElement", npe_s.as_str()));
        }
        writer
            .write_event(XmlEvent::Start(topo))
            .map_err(|e| xml_err(e.to_string()))?;
        write_binary_data_item(
            writer,
            &self.mesh_header.topology_dimensions,
            "Int",
            4,
            self.mesh_header.topology_seek,
            &self.bin_filename,
        )?;
        writer
            .write_event(XmlEvent::End(BytesEnd::new("Topology")))
            .map_err(|e| xml_err(e.to_string()))?;

        // <Geometry GeometryType="XYZ">
        let mut geom = BytesStart::new("Geometry");
        geom.push_attribute(("GeometryType", "XYZ"));
        writer
            .write_event(XmlEvent::Start(geom))
            .map_err(|e| xml_err(e.to_string()))?;
        write_binary_data_item(
            writer,
            &[self.mesh.num_nodes(), 3],
            "Float",
            8,
            self.mesh_header.geometry_seek,
            &self.bin_filename,
        )?;
        writer
            .write_event(XmlEvent::End(BytesEnd::new("Geometry")))
            .map_err(|e| xml_err(e.to_string()))?;

        // Shared mesh ID attributes (`property_id`, optional `external_node_id`/`external_elem_id`)
        write_attribute_record(writer, &self.mesh_header.property_id_attr, &self.bin_filename)?;
        if let Some(ref ext_node) = self.mesh_header.external_node_id_attr {
            write_attribute_record(writer, ext_node, &self.bin_filename)?;
        }
        if let Some(ref ext_elem) = self.mesh_header.external_elem_id_attr {
            write_attribute_record(writer, ext_elem, &self.bin_filename)?;
        }

        // Step-specific field attributes
        for field in fields {
            write_attribute_record(writer, field, &self.bin_filename)?;
        }

        writer
            .write_event(XmlEvent::End(BytesEnd::new("Grid")))
            .map_err(|e| xml_err(e.to_string()))?;
        Ok(())
    }
}

impl ResultSink for XdmfSink {
    fn id(&self) -> &str {
        IO_XDMF_PLUGIN_ID
    }

    fn write_field(&mut self, key: &ResultKey, field: &FieldBuffer) -> KernelResult<()> {
        if field.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::DEVICE_MISMATCH,
                format!(
                    "XdmfSink requires CPU FieldBuffer, got {:?}",
                    field.device()
                ),
            ));
        }

        let loc = key.location.as_str();
        if loc.is_empty() {
            return Err(invalid_field_err("ResultKey location tag must not be empty"));
        }

        let name = field.meta().name.clone();
        let num_nodes = self.mesh.num_nodes();
        let num_elems = self.mesh.num_elements();
        let (tuples, ncomp) = infer_tuples_and_components(&field.meta().shape, field.len())?;

        // Determine XDMF Center & Dimensions and validate tuple counts.
        let (center, dimensions, attr_type) = if loc == LOC_NODE
            || loc == LOC_NODE_SMOOTHED
            || loc.starts_with(&format!("{LOC_NODE_SMOOTHED}:"))
            || loc.starts_with("Node:prop_")
        {
            if tuples != num_nodes {
                return Err(invalid_field_err(format!(
                    "Nodal field '{}' has {} tuples, expected mesh.num_nodes() = {}",
                    name, tuples, num_nodes
                )));
            }
            let (dims, atype) = xdmf_dims_and_attr_type(tuples, ncomp);
            ("Node".to_string(), dims, atype)
        } else if loc == LOC_ELEMENT_CENTER {
            if tuples != num_elems {
                return Err(invalid_field_err(format!(
                    "ElementCenter field '{}' has {} tuples, expected mesh.num_elements() = {}",
                    name, tuples, num_elems
                )));
            }
            let (dims, atype) = xdmf_dims_and_attr_type(tuples, ncomp);
            ("Cell".to_string(), dims, atype)
        } else if loc == LOC_GAUSS_POINT || loc == LOC_ELEMENT_CORNER {
            if num_elems > 0 && tuples % num_elems == 0 {
                let cell_ncomp = (tuples / num_elems).checked_mul(ncomp).ok_or_else(|| {
                    DiagnosticError::new(
                        ErrorDomain::DATA_PLANE,
                        ErrorCode::INDEX_OVERFLOW,
                        "XDMF GaussPoint/ElementCorner component count overflow",
                    )
                })?;
                let (dims, atype) = xdmf_dims_and_attr_type(num_elems, cell_ncomp.max(1));
                ("Cell".to_string(), dims, atype)
            } else {
                let (dims, atype) = xdmf_dims_and_attr_type(tuples, ncomp);
                ("Grid".to_string(), dims, atype)
            }
        } else if loc == LOC_GLOBAL || !loc.is_empty() {
            let (dims, atype) = xdmf_dims_and_attr_type(tuples, ncomp);
            ("Grid".to_string(), dims, atype)
        } else {
            return Err(invalid_field_err("ResultKey location tag must not be empty"));
        };

        // Append raw heavy data directly to `.bin` in O(1) without buffering field data in RAM.
        let (number_type, precision, seek_offset, byte_len, num_values) = {
            let mut bin = self
                .bin_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match field.meta().dtype {
                DType::F64 => {
                    let data = field.as_f64_slice()?;
                    let (seek, blen) = bin.append_f64_slice(data, &self.bin_path)?;
                    ("Float".to_string(), 8usize, seek, blen, data.len())
                }
                DType::Usize => {
                    let data = field.as_usize_slice()?;
                    let i64s: Vec<i64> = data
                        .iter()
                        .map(|&v| {
                            i64::try_from(v).map_err(|_| {
                                DiagnosticError::new(
                                    ErrorDomain::DATA_PLANE,
                                    ErrorCode::INDEX_OVERFLOW,
                                    format!(
                                        "usize value {v} overflows i64 in XDMF field '{name}'"
                                    ),
                                )
                            })
                        })
                        .collect::<KernelResult<Vec<_>>>()?;
                    let (seek, blen) = bin.append_i64_slice(&i64s, &self.bin_path)?;
                    ("Int".to_string(), 8usize, seek, blen, i64s.len())
                }
            }
        };

        let dkey = DatasetKey {
            branch_id: key.branch_id.clone(),
            subcase_id: key.subcase_id,
            step_id: key.step_id,
        };
        let step_fields = self.steps.entry(dkey).or_default();

        // Preserve strict separation if the same field name appears at different locations
        // (e.g. raw ElementCenter `stress` vs GaussPoint `stress`).
        let stored_key = if let Some(existing) = step_fields.get(&name) {
            if existing.location == loc {
                name.clone()
            } else {
                format!("{name}__{}", sanitize_filename_component(loc))
            }
        } else {
            name.clone()
        };

        step_fields.insert(
            stored_key.clone(),
            XdmfFieldRecord {
                name: stored_key,
                location: loc.to_string(),
                center,
                attribute_type: attr_type,
                number_type,
                precision,
                dimensions,
                seek_offset,
                byte_len,
                num_values,
            },
        );
        self.fields_written += 1;

        Ok(())
    }

    fn flush(&mut self) -> KernelResult<()> {
        {
            let mut bin = self
                .bin_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            bin.flush(&self.bin_path)?;
        }

        let report = self.report();
        let xmf_bytes = self.render_xmf_bytes(&report)?;
        fs::write(&self.xmf_path, &xmf_bytes)
            .map_err(|e| fs_err(self.xmf_path.display().to_string(), e))?;

        if self.config.write_manifest_sidecar {
            let manifest_json = serde_json::to_vec_pretty(&report)
                .map_err(|e| codec_err(format!("Failed to serialize XDMF manifest JSON: {e}")))?;
            fs::write(&self.manifest_path, &manifest_json)
                .map_err(|e| fs_err(self.manifest_path.display().to_string(), e))?;
        }

        Ok(())
    }
}

/// Pure-Rust binary reader verifying bit-exact round-trip of IEEE-754 little-endian `f64`
/// arrays stored at `byte_offset` in an XDMF heavy `.bin` file.
pub fn read_xdmf_heavy_f64(
    bin_path: impl AsRef<Path>,
    byte_offset: u64,
    count: usize,
) -> KernelResult<Vec<f64>> {
    let path = bin_path.as_ref();
    let byte_len = count
        .checked_mul(8)
        .ok_or_else(|| codec_err("read_xdmf_heavy_f64 byte length overflow"))?;
    let raw = read_exact_at(path, byte_offset, byte_len)?;
    let mut out = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(8) {
        out.push(f64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]));
    }
    Ok(out)
}

/// Pure-Rust binary reader for little-endian `i32` heavy-data arrays (such as XDMF topology
/// connectivity and `property_id`) stored at `byte_offset` in `.bin`.
pub fn read_xdmf_heavy_i32(
    bin_path: impl AsRef<Path>,
    byte_offset: u64,
    count: usize,
) -> KernelResult<Vec<i32>> {
    let path = bin_path.as_ref();
    let byte_len = count
        .checked_mul(4)
        .ok_or_else(|| codec_err("read_xdmf_heavy_i32 byte length overflow"))?;
    let raw = read_exact_at(path, byte_offset, byte_len)?;
    let mut out = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(4) {
        out.push(i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

/// Pure-Rust binary reader for little-endian `i64` heavy-data arrays (such as external IDs
/// and `DType::Usize` fields) stored at `byte_offset` in `.bin`.
pub fn read_xdmf_heavy_i64(
    bin_path: impl AsRef<Path>,
    byte_offset: u64,
    count: usize,
) -> KernelResult<Vec<i64>> {
    let path = bin_path.as_ref();
    let byte_len = count
        .checked_mul(8)
        .ok_or_else(|| codec_err("read_xdmf_heavy_i64 byte length overflow"))?;
    let raw = read_exact_at(path, byte_offset, byte_len)?;
    let mut out = Vec::with_capacity(count);
    for chunk in raw.chunks_exact(8) {
        out.push(i64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]));
    }
    Ok(out)
}

fn read_exact_at(path: &Path, byte_offset: u64, byte_len: usize) -> KernelResult<Vec<u8>> {
    let mut file = File::open(path).map_err(|e| fs_err(path.display().to_string(), e))?;
    let file_len = file
        .metadata()
        .map_err(|e| fs_err(path.display().to_string(), e))?
        .len();
    let end = byte_offset
        .checked_add(byte_len as u64)
        .ok_or_else(|| codec_err("XDMF binary read offset overflow"))?;
    if end > file_len {
        return Err(codec_err(format!(
            "XDMF binary read out of bounds for '{}': requested [{}..{}) exceeds file size {}",
            path.display(),
            byte_offset,
            end,
            file_len
        )));
    }
    file.seek(SeekFrom::Start(byte_offset))
        .map_err(|e| fs_err(path.display().to_string(), e))?;
    let mut buf = vec![0u8; byte_len];
    file.read_exact(&mut buf)
        .map_err(|e| fs_err(path.display().to_string(), e))?;
    Ok(buf)
}

fn ordered_elements(mesh: &MeshIR) -> Vec<OrderedElem> {
    let mut elems = Vec::with_capacity(mesh.num_elements());
    for block in &mesh.blocks {
        for (local_idx, &elem_id) in block.elem_ids.iter().enumerate() {
            elems.push(OrderedElem {
                elem_id,
                property_id: block.property_id,
                cell_type: block.cell_type,
                nodes: block.nodes_of(local_idx).to_vec(),
            });
        }
    }
    elems.sort_by_key(|e| e.elem_id);
    elems
}

fn write_mesh_binary_header(
    mesh: &MeshIR,
    include_external_ids: bool,
    bin: &mut BinaryWriterState,
    bin_path: &Path,
) -> KernelResult<MeshBinaryHeader> {
    let elems = ordered_elements(mesh);
    let num_elems = elems.len();
    let num_nodes = mesh.num_nodes();

    let first_ct = elems.first().map(|e| e.cell_type);
    let is_homogeneous = first_ct
        .map(|ct| elems.iter().all(|e| e.cell_type == ct))
        .unwrap_or(false);

    let (topology_type, topology_nodes_per_element, topology_dimensions, topo_i32) =
        if is_homogeneous {
            let ct = first_ct.expect("non-empty homogeneous mesh");
            let spec = xdmf_topology_spec(ct);
            let mut conn = Vec::with_capacity(num_elems * spec.nodes_per_element);
            for e in &elems {
                for &nid in &e.nodes {
                    let idx = i32::try_from(nid.0).map_err(|_| {
                        DiagnosticError::new(
                            ErrorDomain::DATA_PLANE,
                            ErrorCode::INDEX_OVERFLOW,
                            format!("Node index {} overflows i32 in XDMF topology", nid.0),
                        )
                    })?;
                    conn.push(idx);
                }
            }
            let npe_attr = if spec.mixed_needs_node_count {
                Some(spec.nodes_per_element)
            } else {
                None
            };
            (
                spec.topology_type.to_string(),
                npe_attr,
                vec![num_elems, spec.nodes_per_element],
                conn,
            )
        } else {
            let mut mixed = Vec::new();
            for e in &elems {
                let spec = xdmf_topology_spec(e.cell_type);
                mixed.push(spec.mixed_id);
                if spec.mixed_needs_node_count {
                    mixed.push(spec.nodes_per_element as i32);
                }
                for &nid in &e.nodes {
                    let idx = i32::try_from(nid.0).map_err(|_| {
                        DiagnosticError::new(
                            ErrorDomain::DATA_PLANE,
                            ErrorCode::INDEX_OVERFLOW,
                            format!("Node index {} overflows i32 in XDMF mixed topology", nid.0),
                        )
                    })?;
                    mixed.push(idx);
                }
            }
            let len = mixed.len();
            ("Mixed".to_string(), None, vec![len], mixed)
        };

    let (topology_seek, _) = bin.append_i32_slice(&topo_i32, bin_path)?;

    let mut flat_coords = Vec::with_capacity(num_nodes * 3);
    for c in &mesh.coords {
        flat_coords.extend_from_slice(c);
    }
    let (geometry_seek, _) = bin.append_f64_slice(&flat_coords, bin_path)?;

    // Cell `property_id` (i32)
    let prop_ids: Vec<i32> = elems
        .iter()
        .map(|e| {
            i32::try_from(e.property_id.0).map_err(|_| {
                DiagnosticError::new(
                    ErrorDomain::DATA_PLANE,
                    ErrorCode::INDEX_OVERFLOW,
                    format!("PropertyId {} overflows i32 in XDMF", e.property_id.0),
                )
            })
        })
        .collect::<KernelResult<Vec<_>>>()?;
    let (prop_seek, prop_blen) = bin.append_i32_slice(&prop_ids, bin_path)?;
    let property_id_attr = XdmfFieldRecord {
        name: "property_id".to_string(),
        location: LOC_ELEMENT_CENTER.to_string(),
        center: "Cell".to_string(),
        attribute_type: "Scalar".to_string(),
        number_type: "Int".to_string(),
        precision: 4,
        dimensions: vec![num_elems],
        seek_offset: prop_seek,
        byte_len: prop_blen,
        num_values: prop_ids.len(),
    };

    let (external_node_id_attr, external_elem_id_attr) = if include_external_ids {
        let ext_nodes: Vec<i64> = (0..num_nodes)
            .map(|i| {
                mesh.external_ids
                    .external_node_id(NodeId(i))
                    .unwrap_or((i + 1) as i64)
            })
            .collect();
        let (en_seek, en_blen) = bin.append_i64_slice(&ext_nodes, bin_path)?;
        let node_attr = XdmfFieldRecord {
            name: "external_node_id".to_string(),
            location: LOC_NODE.to_string(),
            center: "Node".to_string(),
            attribute_type: "Scalar".to_string(),
            number_type: "Int".to_string(),
            precision: 8,
            dimensions: vec![num_nodes],
            seek_offset: en_seek,
            byte_len: en_blen,
            num_values: ext_nodes.len(),
        };

        let ext_elems: Vec<i64> = elems
            .iter()
            .enumerate()
            .map(|(idx, e)| {
                mesh.external_ids
                    .external_elem_id(e.elem_id)
                    .unwrap_or((idx + 1) as i64)
            })
            .collect();
        let (ee_seek, ee_blen) = bin.append_i64_slice(&ext_elems, bin_path)?;
        let elem_attr = XdmfFieldRecord {
            name: "external_elem_id".to_string(),
            location: LOC_ELEMENT_CENTER.to_string(),
            center: "Cell".to_string(),
            attribute_type: "Scalar".to_string(),
            number_type: "Int".to_string(),
            precision: 8,
            dimensions: vec![num_elems],
            seek_offset: ee_seek,
            byte_len: ee_blen,
            num_values: ext_elems.len(),
        };
        (Some(node_attr), Some(elem_attr))
    } else {
        (None, None)
    };

    Ok(MeshBinaryHeader {
        topology_type,
        topology_nodes_per_element,
        topology_dimensions,
        topology_seek,
        geometry_seek,
        property_id_attr,
        external_node_id_attr,
        external_elem_id_attr,
    })
}

fn xdmf_dims_and_attr_type(tuples: usize, ncomp: usize) -> (Vec<usize>, String) {
    match ncomp {
        0 | 1 => (vec![tuples], "Scalar".to_string()),
        3 => (vec![tuples, 3], "Vector".to_string()),
        6 => (vec![tuples, 6], "Tensor6".to_string()),
        9 => (vec![tuples, 9], "Tensor".to_string()),
        k => (vec![tuples, k], "Matrix".to_string()),
    }
}

fn format_dims(dims: &[usize]) -> String {
    dims.iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(" ")
}

fn write_attribute_record(
    writer: &mut Writer<Vec<u8>>,
    rec: &XdmfFieldRecord,
    bin_filename: &str,
) -> KernelResult<()> {
    let mut attr = BytesStart::new("Attribute");
    attr.push_attribute(("Name", rec.name.as_str()));
    attr.push_attribute(("AttributeType", rec.attribute_type.as_str()));
    attr.push_attribute(("Center", rec.center.as_str()));
    writer
        .write_event(XmlEvent::Start(attr))
        .map_err(|e| xml_err(e.to_string()))?;

    write_binary_data_item(
        writer,
        &rec.dimensions,
        &rec.number_type,
        rec.precision,
        rec.seek_offset,
        bin_filename,
    )?;

    writer
        .write_event(XmlEvent::End(BytesEnd::new("Attribute")))
        .map_err(|e| xml_err(e.to_string()))?;
    Ok(())
}

fn write_binary_data_item(
    writer: &mut Writer<Vec<u8>>,
    dims: &[usize],
    number_type: &str,
    precision: usize,
    seek_offset: u64,
    bin_filename: &str,
) -> KernelResult<()> {
    let mut item = BytesStart::new("DataItem");
    let dims_s = format_dims(dims);
    let prec_s = precision.to_string();
    let seek_s = seek_offset.to_string();
    item.push_attribute(("Dimensions", dims_s.as_str()));
    item.push_attribute(("NumberType", number_type));
    item.push_attribute(("Precision", prec_s.as_str()));
    item.push_attribute(("Format", "Binary"));
    item.push_attribute(("Endian", "Little"));
    item.push_attribute(("Seek", seek_s.as_str()));
    writer
        .write_event(XmlEvent::Start(item))
        .map_err(|e| xml_err(e.to_string()))?;
    writer
        .write_event(XmlEvent::Text(BytesText::new(bin_filename)))
        .map_err(|e| xml_err(e.to_string()))?;
    writer
        .write_event(XmlEvent::End(BytesEnd::new("DataItem")))
        .map_err(|e| xml_err(e.to_string()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    use fem_ir::mesh::{ElementBlock, ExternalIdMap};
    use quick_xml::events::Event as XmlReadEvent;
    use quick_xml::{Reader, XmlVersion};

    static XDMF_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

    fn temp_xdmf_dir(tag: &str) -> PathBuf {
        let id = XDMF_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "rustulation_xdmf_{tag}_{}_{id}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create xdmf temp dir");
        dir
    }

    #[test]
    fn all_eleven_cell_types_have_distinct_xdmf_topology_codes() {
        let all = [
            CellType::Line2,
            CellType::Tri3,
            CellType::Quad4,
            CellType::Quad8,
            CellType::Tet4,
            CellType::Tet10,
            CellType::Hex8,
            CellType::Hex20,
            CellType::Wedge6,
            CellType::Wedge15,
            CellType::Pyramid5,
        ];
        let mut seen_ids = std::collections::BTreeSet::new();
        let mut seen_names = std::collections::BTreeSet::new();
        for ct in all {
            let spec = xdmf_topology_spec(ct);
            assert_eq!(spec.nodes_per_element, ct.num_nodes());
            assert!(seen_ids.insert(spec.mixed_id), "duplicate mixed_id for {ct:?}");
            assert!(
                seen_names.insert(spec.topology_type),
                "duplicate topology_type for {ct:?}"
            );
        }
        assert_eq!(seen_ids.len(), 11);
        assert_eq!(seen_names.len(), 11);
    }

    #[test]
    fn xdmf_sink_homogeneous_multistep_temporal_and_bit_exact_roundtrip() {
        // 2-element Quad4 mesh (6 nodes)
        let coords = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
        ];
        let mut b = ElementBlock::new(CellType::Quad4, PropertyId(7));
        b.push_element(ElemId(0), &[NodeId(0), NodeId(1), NodeId(4), NodeId(3)])
            .unwrap();
        b.push_element(ElemId(1), &[NodeId(1), NodeId(2), NodeId(5), NodeId(4)])
            .unwrap();
        let mesh = MeshIR {
            coords,
            blocks: vec![b],
            groups: vec![],
            frames: BTreeMap::new(),
            node_frames: BTreeMap::new(),
            external_ids: ExternalIdMap::one_based(6, 2),
            units_tag: Some("MPa".to_string()),
        };

        let dir = temp_xdmf_dir("homogeneous");
        let mut sink = XdmfSink::new(mesh, XdmfConfig::new(&dir)).unwrap();
        assert_eq!(sink.id(), IO_XDMF_PLUGIN_ID);

        let mut expected_u = Vec::new();
        let mut expected_s = Vec::new();
        for step in 0..3u32 {
            let t = 0.25 * f64::from(step);
            sink.set_timestep("main", 1, step, t);
            let u_vals: Vec<f64> = (0..18)
                .map(|i| (f64::from(step + 1)) * 1e-3 * ((i as f64) + 0.123456789012345))
                .collect();
            let s_vals: Vec<f64> = (0..12)
                .map(|i| (f64::from(step + 1)) * 50.0 + (i as f64) * 3.141592653589793)
                .collect();
            expected_u.push(u_vals.clone());
            expected_s.push(s_vals.clone());

            let u_buf = FieldBuffer::new_f64(
                "displacement",
                vec![6, 3],
                LocationTag::new(LOC_NODE),
                Some("mm".to_string()),
                u_vals,
            )
            .unwrap();
            let s_buf = FieldBuffer::new_f64(
                "stress",
                vec![2, 6],
                LocationTag::new(LOC_ELEMENT_CENTER),
                Some("MPa".to_string()),
                s_vals,
            )
            .unwrap();

            sink.write_field(
                &ResultKey {
                    branch_id: "main".to_string(),
                    subcase_id: 1,
                    step_id: step,
                    location: LocationTag::new(LOC_NODE),
                },
                &u_buf,
            )
            .unwrap();
            sink.write_field(
                &ResultKey {
                    branch_id: "main".to_string(),
                    subcase_id: 1,
                    step_id: step,
                    location: LocationTag::new(LOC_ELEMENT_CENTER),
                },
                &s_buf,
            )
            .unwrap();
        }
        sink.flush().unwrap();

        let report = sink.report();
        assert_eq!(report.num_steps, 3);
        assert_eq!(report.fields_written, 6);
        assert_eq!(report.topology_type, "Quadrilateral");
        assert!(report.total_binary_bytes > 0);
        assert!(report.xmf_path.exists());
        assert!(report.bin_path.exists());
        assert!(report.manifest_path.exists());

        // Verify JSON manifest sidecar round-trips cleanly.
        let sidecar_bytes = fs::read(&report.manifest_path).unwrap();
        let sidecar: XdmfExportReport = serde_json::from_slice(&sidecar_bytes).unwrap();
        assert_eq!(sidecar, report);

        // Verify bit-exact round-trip of every step's displacement & stress via read_xdmf_heavy_f64.
        for (idx, step) in report.steps.iter().enumerate() {
            let u_rec = step
                .fields
                .iter()
                .find(|f| f.name == "displacement")
                .unwrap();
            assert_eq!(u_rec.center, "Node");
            assert_eq!(u_rec.attribute_type, "Vector");
            assert_eq!(u_rec.dimensions, vec![6, 3]);
            assert_eq!(u_rec.seek_offset % 8, 0);
            let got_u = read_xdmf_heavy_f64(&report.bin_path, u_rec.seek_offset, u_rec.num_values)
                .unwrap();
            for (g, e) in got_u.iter().zip(expected_u[idx].iter()) {
                assert_eq!(g.to_bits(), e.to_bits());
            }

            let s_rec = step.fields.iter().find(|f| f.name == "stress").unwrap();
            assert_eq!(s_rec.center, "Cell");
            assert_eq!(s_rec.attribute_type, "Tensor6");
            assert_eq!(s_rec.dimensions, vec![2, 6]);
            assert_eq!(s_rec.seek_offset % 8, 0);
            let got_s = read_xdmf_heavy_f64(&report.bin_path, s_rec.seek_offset, s_rec.num_values)
                .unwrap();
            for (g, e) in got_s.iter().zip(expected_s[idx].iter()) {
                assert_eq!(g.to_bits(), e.to_bits());
            }
        }

        // Verify XML parses cleanly with quick-xml and has Temporal Collection structure.
        let xmf = fs::read_to_string(&report.xmf_path).unwrap();
        let mut reader = Reader::from_str(&xmf);
        reader.config_mut().trim_text(true);
        let mut saw_temporal = false;
        let mut uniform_grids = 0usize;
        let mut time_values = Vec::new();
        loop {
            match reader.read_event().unwrap() {
                XmlReadEvent::Start(e) if e.name().as_ref() == "Grid" => {
                    let mut gtype = String::new();
                    let mut ctype = String::new();
                    for attr in e.attributes().flatten() {
                        let v = attr
                            .normalized_value(XmlVersion::default())
                            .unwrap()
                            .into_owned();
                        match attr.key.as_ref() {
                            "GridType" => gtype = v,
                            "CollectionType" => ctype = v,
                            _ => {}
                        }
                    }
                    if gtype == "Collection" && ctype == "Temporal" {
                        saw_temporal = true;
                    } else if gtype == "Uniform" {
                        uniform_grids += 1;
                    }
                }
                XmlReadEvent::Empty(e) if e.name().as_ref() == "Time" => {
                    for attr in e.attributes().flatten() {
                        if attr.key.as_ref() == "Value" {
                            time_values.push(
                                attr.normalized_value(XmlVersion::default())
                                    .unwrap()
                                    .into_owned(),
                            );
                        }
                    }
                }
                XmlReadEvent::Eof => break,
                _ => {}
            }
        }
        assert!(saw_temporal);
        assert_eq!(uniform_grids, 3);
        assert_eq!(time_values, vec!["0", "0.25", "0.5"]);

        // Out-of-bounds read must fail cleanly.
        assert!(read_xdmf_heavy_f64(&report.bin_path, report.total_binary_bytes, 1).is_err());

        let _ = fs::remove_dir_all(&dir);
    }
}
