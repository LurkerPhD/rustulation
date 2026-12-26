//! Strictly compliant VTK XML UnstructuredGrid (`.vtu`) and ParaView collection (`.pvd`)
//! result sink (`io.export_vtu`).
//!
//! ## VTK XML Compliance Guarantees
//! - `<Points>`, `<Cells>`, `<PointData>`, and `<CellData>` are strictly nested inside `<Piece>`.
//! - Binary Base64 encoding supports both uncompressed (`UInt32` length header + raw bytes)
//!   and `vtkZLibDataCompressor` (separate Base64-encoded `UInt32` compression header followed
//!   by Base64-encoded zlib blocks per VTK's `vtkXMLWriter`/`vtkXMLDataParser` specification).
//! - `ExternalIdMap` is preserved via `external_node_id` (`PointData`) and `external_elem_id`
//!   (`CellData`) arrays, alongside `property_id` (`CellData`).
//! - Raw Gauss-point / element fields are strictly separated from per-property smoothed nodal
//!   fields so material discontinuities are never averaged across `PropertyId` boundaries.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use base64::engine::general_purpose::STANDARD as BASE64_STD;
use base64::Engine;
use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use kernel::data_plane::{DType, DeviceKind, FieldBuffer, LocationTag};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use kits::diagnostics::{LOC_ELEMENT_CENTER, LOC_ELEMENT_CORNER, LOC_GAUSS_POINT, LOC_GLOBAL, LOC_NODE};
use kits::variational::mesh::{CellType, ElemId, MeshIR, NodeId, PropertyId};
use kits::variational::solver::{ResultKey, ResultSink};
use quick_xml::events::{BytesDecl, BytesEnd, BytesStart, BytesText, Event as XmlEvent};
use quick_xml::Writer;
use serde::{Deserialize, Serialize};

use crate::error::{codec_err, fs_err, invalid_field_err, sanitize_filename_component, xml_err};

/// Plugin identifier for the VTU/PVD export result sink.
pub const IO_EXPORT_VTU_ID: &str = "io.export_vtu";

/// Default VTK zlib block size (32 KiB, matching VTK's default `vtkZLibDataCompressor`).
pub const DEFAULT_VTK_ZLIB_BLOCK_SIZE: usize = 32_768;

/// Location tag prefix for per-property smoothed nodal fields.
pub const LOC_NODE_SMOOTHED: &str = "NodeSmoothed";

/// Compression mode for VTK XML binary arrays.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VtuCompression {
    /// Uncompressed little-endian binary Base64 (`UInt32` byte-length header + raw bytes).
    None,
    /// Pure-Rust zlib (`miniz_oxide`) matching `compressor="vtkZLibDataCompressor"`.
    Zlib {
        /// Deflate compression level (`0..=9`, default `6`).
        level: u32,
        /// Uncompressed block chunk size in bytes (default `32768`).
        block_size: usize,
    },
}

impl Default for VtuCompression {
    fn default() -> Self {
        Self::Zlib {
            level: 6,
            block_size: DEFAULT_VTK_ZLIB_BLOCK_SIZE,
        }
    }
}

/// Configuration for `VtuPvdSink`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VtuPvdConfig {
    pub output_dir: PathBuf,
    pub collection_name: String,
    pub compression: VtuCompression,
    pub include_external_ids: bool,
    pub per_property_group_smoothing: bool,
}

impl VtuPvdConfig {
    pub fn new(output_dir: impl Into<PathBuf>) -> Self {
        Self {
            output_dir: output_dir.into(),
            collection_name: "results".to_string(),
            compression: VtuCompression::default(),
            include_external_ids: true,
            per_property_group_smoothing: true,
        }
    }
}

/// Key identifying a single `.vtu` dataset file in the `.pvd` collection.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DatasetKey {
    pub branch_id: String,
    pub subcase_id: u32,
    pub step_id: u32,
}

/// Metadata recorded for every `<DataSet .../>` entry written into the `.pvd` collection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PvdEntry {
    pub branch_id: String,
    pub subcase_id: u32,
    pub step_id: u32,
    pub locations: Vec<String>,
    pub timestep: f64,
    pub group: String,
    pub part: usize,
    pub relative_file: String,
    pub full_path: PathBuf,
}

/// Per-property smoothed nodal field paired with a finite 1.0/0.0 validity mask
/// indicating which nodes belong to `property_id`.
#[derive(Debug, Clone)]
pub struct PropertySmoothedField {
    pub property_id: PropertyId,
    pub field: FieldBuffer,
    pub valid_node_mask: FieldBuffer,
}

#[derive(Debug, Default, Clone)]
struct DatasetRecord {
    locations: BTreeSet<String>,
    point_data: BTreeMap<String, FieldBuffer>,
    smoothed_point_data: BTreeMap<String, FieldBuffer>,
    cell_data_raw: BTreeMap<String, FieldBuffer>,
    gauss_point_raw: BTreeMap<String, FieldBuffer>,
    element_corner_raw: BTreeMap<String, FieldBuffer>,
    field_data: BTreeMap<String, FieldBuffer>,
}

/// Encodes raw little-endian bytes into VTK XML uncompressed Base64 (`header_type="UInt32"`).
pub fn encode_vtk_binary_uncompressed(raw: &[u8]) -> KernelResult<String> {
    let len_u32 = u32::try_from(raw.len()).map_err(|_| {
        DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INDEX_OVERFLOW,
            format!("VTK binary array byte length {} overflows UInt32 header", raw.len()),
        )
    })?;
    let mut buf = Vec::with_capacity(4 + raw.len());
    buf.extend_from_slice(&len_u32.to_le_bytes());
    buf.extend_from_slice(raw);
    Ok(BASE64_STD.encode(&buf))
}

/// Decodes a VTK XML uncompressed Base64 string (`header_type="UInt32"`) into raw bytes.
pub fn decode_vtk_binary_uncompressed(encoded: &str) -> KernelResult<Vec<u8>> {
    let clean: String = encoded.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    let decoded = BASE64_STD
        .decode(clean.as_bytes())
        .map_err(|e| codec_err(format!("Invalid Base64 in uncompressed VTK array: {e}")))?;
    if decoded.len() < 4 {
        return Err(codec_err(format!(
            "Uncompressed VTK binary payload too short ({} bytes, need >= 4)",
            decoded.len()
        )));
    }
    let expected_len =
        u32::from_le_bytes([decoded[0], decoded[1], decoded[2], decoded[3]]) as usize;
    let payload = &decoded[4..];
    if payload.len() != expected_len {
        return Err(codec_err(format!(
            "Uncompressed VTK binary length mismatch: header declares {expected_len} bytes, got {}",
            payload.len()
        )));
    }
    Ok(payload.to_vec())
}

/// Encodes raw little-endian bytes into VTK XML `vtkZLibDataCompressor` Base64 (`header_type="UInt32"`).
///
/// Per VTK's `vtkXMLWriter` specification, the `UInt32` compression header
/// `[num_blocks, block_size, last_block_size, csize_0, ..., csize_{k-1}]` is Base64-encoded
/// as its own stream immediately followed by the Base64-encoded concatenated zlib blocks.
pub fn encode_vtk_binary_zlib(raw: &[u8], level: u32, block_size: usize) -> KernelResult<String> {
    if block_size == 0 {
        return Err(codec_err("VTK zlib block_size must be >= 1"));
    }
    let block_size_u32 = u32::try_from(block_size).map_err(|_| {
        DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INDEX_OVERFLOW,
            format!("VTK zlib block_size {block_size} overflows UInt32"),
        )
    })?;

    if raw.is_empty() {
        let mut header_bytes = Vec::with_capacity(12);
        header_bytes.extend_from_slice(&0u32.to_le_bytes());
        header_bytes.extend_from_slice(&0u32.to_le_bytes());
        header_bytes.extend_from_slice(&0u32.to_le_bytes());
        return Ok(BASE64_STD.encode(&header_bytes));
    }

    let chunks: Vec<&[u8]> = raw.chunks(block_size).collect();
    let num_blocks = u32::try_from(chunks.len()).map_err(|_| {
        DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INDEX_OVERFLOW,
            "VTK zlib block count overflows UInt32",
        )
    })?;
    let last_block_size = u32::try_from(chunks.last().map(|c| c.len()).unwrap_or(0)).map_err(|_| {
        DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::INDEX_OVERFLOW,
            "VTK zlib last block size overflows UInt32",
        )
    })?;

    let compression = Compression::new(level.min(9));
    let mut compressed_sizes: Vec<u32> = Vec::with_capacity(chunks.len());
    let mut compressed_payload = Vec::new();

    for chunk in chunks {
        let mut encoder = ZlibEncoder::new(Vec::new(), compression);
        encoder
            .write_all(chunk)
            .map_err(|e| codec_err(format!("zlib compress write failed: {e}")))?;
        let compressed = encoder
            .finish()
            .map_err(|e| codec_err(format!("zlib compress finish failed: {e}")))?;
        let csize = u32::try_from(compressed.len()).map_err(|_| {
            DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::INDEX_OVERFLOW,
                "Compressed VTK block size overflows UInt32",
            )
        })?;
        compressed_sizes.push(csize);
        compressed_payload.extend_from_slice(&compressed);
    }

    let mut header_bytes = Vec::with_capacity((3 + compressed_sizes.len()) * 4);
    header_bytes.extend_from_slice(&num_blocks.to_le_bytes());
    header_bytes.extend_from_slice(&block_size_u32.to_le_bytes());
    header_bytes.extend_from_slice(&last_block_size.to_le_bytes());
    for csize in compressed_sizes {
        header_bytes.extend_from_slice(&csize.to_le_bytes());
    }

    let header_b64 = BASE64_STD.encode(&header_bytes);
    let payload_b64 = BASE64_STD.encode(&compressed_payload);
    Ok(format!("{header_b64}{payload_b64}"))
}

/// Decodes a VTK XML `vtkZLibDataCompressor` Base64 string (`header_type="UInt32"`) into raw bytes.
pub fn decode_vtk_binary_zlib(encoded: &str) -> KernelResult<Vec<u8>> {
    let clean: String = encoded.chars().filter(|c| !c.is_ascii_whitespace()).collect();
    // First 3 UInt32 values = 12 bytes = exactly 16 Base64 characters (zero padding).
    if clean.len() < 16 {
        return Err(codec_err(format!(
            "Compressed VTK header too short ({} base64 chars, need >= 16)",
            clean.len()
        )));
    }
    let prefix = BASE64_STD
        .decode(&clean.as_bytes()[..16])
        .map_err(|e| codec_err(format!("Invalid Base64 in compressed VTK header prefix: {e}")))?;
    if prefix.len() != 12 {
        return Err(codec_err(format!(
            "Expected 12-byte compressed VTK header prefix, got {}",
            prefix.len()
        )));
    }

    let num_blocks = u32::from_le_bytes([prefix[0], prefix[1], prefix[2], prefix[3]]) as usize;
    let block_size = u32::from_le_bytes([prefix[4], prefix[5], prefix[6], prefix[7]]) as usize;
    let last_block_size =
        u32::from_le_bytes([prefix[8], prefix[9], prefix[10], prefix[11]]) as usize;

    let header_bytes_len = (3usize.checked_add(num_blocks))
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| codec_err("Compressed VTK header length overflow"))?;
    let header_b64_len = header_bytes_len.div_ceil(3) * 4;
    if clean.len() < header_b64_len {
        return Err(codec_err(format!(
            "Compressed VTK stream truncated in header: need {header_b64_len} base64 chars, got {}",
            clean.len()
        )));
    }

    let header_bytes = BASE64_STD
        .decode(&clean.as_bytes()[..header_b64_len])
        .map_err(|e| codec_err(format!("Invalid Base64 in compressed VTK header: {e}")))?;
    if header_bytes.len() != header_bytes_len {
        return Err(codec_err(format!(
            "Compressed VTK header decoded to {} bytes, expected {header_bytes_len}",
            header_bytes.len()
        )));
    }

    if num_blocks == 0 {
        return Ok(Vec::new());
    }

    let mut compressed_sizes = Vec::with_capacity(num_blocks);
    let mut total_compressed: usize = 0;
    for i in 0..num_blocks {
        let off = (3 + i) * 4;
        let sz = u32::from_le_bytes([
            header_bytes[off],
            header_bytes[off + 1],
            header_bytes[off + 2],
            header_bytes[off + 3],
        ]) as usize;
        compressed_sizes.push(sz);
        total_compressed = total_compressed
            .checked_add(sz)
            .ok_or_else(|| codec_err("Compressed VTK payload size overflow"))?;
    }

    let payload_bytes = BASE64_STD
        .decode(&clean.as_bytes()[header_b64_len..])
        .map_err(|e| codec_err(format!("Invalid Base64 in compressed VTK payload: {e}")))?;
    if payload_bytes.len() != total_compressed {
        return Err(codec_err(format!(
            "Compressed VTK payload byte length mismatch: header declares {total_compressed}, got {}",
            payload_bytes.len()
        )));
    }

    let total_uncompressed = (num_blocks - 1)
        .checked_mul(block_size)
        .and_then(|v| v.checked_add(last_block_size))
        .ok_or_else(|| codec_err("Uncompressed VTK size overflow"))?;
    let mut out = Vec::with_capacity(total_uncompressed);
    let mut cursor = 0usize;

    for (idx, csize) in compressed_sizes.into_iter().enumerate() {
        let slice = &payload_bytes[cursor..cursor + csize];
        cursor += csize;
        let expected_block = if idx + 1 == num_blocks {
            last_block_size
        } else {
            block_size
        };
        let mut decoder = ZlibDecoder::new(slice);
        let mut block = Vec::with_capacity(expected_block);
        decoder
            .read_to_end(&mut block)
            .map_err(|e| codec_err(format!("zlib decompress failed on block {idx}: {e}")))?;
        if block.len() != expected_block {
            return Err(codec_err(format!(
                "Decompressed VTK block {idx} length {} != expected {expected_block}",
                block.len()
            )));
        }
        out.extend_from_slice(&block);
    }

    Ok(out)
}

fn encode_vtk_bytes(raw: &[u8], compression: VtuCompression) -> KernelResult<String> {
    match compression {
        VtuCompression::None => encode_vtk_binary_uncompressed(raw),
        VtuCompression::Zlib { level, block_size } => {
            encode_vtk_binary_zlib(raw, level, block_size)
        }
    }
}

/// Decodes a VTK XML binary Base64 array according to `compression` into `Vec<f64>`.
pub fn decode_vtk_f64_array(encoded: &str, compression: VtuCompression) -> KernelResult<Vec<f64>> {
    let raw = match compression {
        VtuCompression::None => decode_vtk_binary_uncompressed(encoded)?,
        VtuCompression::Zlib { .. } => decode_vtk_binary_zlib(encoded)?,
    };
    if raw.len() % 8 != 0 {
        return Err(codec_err(format!(
            "Decoded Float64 VTK byte length {} is not a multiple of 8",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(raw.len() / 8);
    for chunk in raw.chunks_exact(8) {
        out.push(f64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]));
    }
    Ok(out)
}

/// Decodes a VTK XML binary Base64 array according to `compression` into `Vec<i64>`.
pub fn decode_vtk_i64_array(encoded: &str, compression: VtuCompression) -> KernelResult<Vec<i64>> {
    let raw = match compression {
        VtuCompression::None => decode_vtk_binary_uncompressed(encoded)?,
        VtuCompression::Zlib { .. } => decode_vtk_binary_zlib(encoded)?,
    };
    if raw.len() % 8 != 0 {
        return Err(codec_err(format!(
            "Decoded Int64 VTK byte length {} is not a multiple of 8",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(raw.len() / 8);
    for chunk in raw.chunks_exact(8) {
        out.push(i64::from_le_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]));
    }
    Ok(out)
}

/// Decodes a VTK XML binary Base64 array according to `compression` into `Vec<u32>`.
pub fn decode_vtk_u32_array(encoded: &str, compression: VtuCompression) -> KernelResult<Vec<u32>> {
    let raw = match compression {
        VtuCompression::None => decode_vtk_binary_uncompressed(encoded)?,
        VtuCompression::Zlib { .. } => decode_vtk_binary_zlib(encoded)?,
    };
    if raw.len() % 4 != 0 {
        return Err(codec_err(format!(
            "Decoded UInt32 VTK byte length {} is not a multiple of 4",
            raw.len()
        )));
    }
    let mut out = Vec::with_capacity(raw.len() / 4);
    for chunk in raw.chunks_exact(4) {
        out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

/// Decodes a VTK XML binary Base64 array according to `compression` into `Vec<u8>`.
pub fn decode_vtk_u8_array(encoded: &str, compression: VtuCompression) -> KernelResult<Vec<u8>> {
    match compression {
        VtuCompression::None => decode_vtk_binary_uncompressed(encoded),
        VtuCompression::Zlib { .. } => decode_vtk_binary_zlib(encoded),
    }
}

/// Computes nodal smoothed fields independently per `PropertyId` group (`per_property_group = true` per §5.2).
///
/// Elements belonging to different `PropertyId` groups are NEVER averaged together across
/// shared interface nodes, preserving true material stress jumps.
pub fn smooth_element_field_per_property(
    mesh: &MeshIR,
    elem_field: &FieldBuffer,
) -> KernelResult<BTreeMap<PropertyId, PropertySmoothedField>> {
    if elem_field.device() != DeviceKind::Cpu {
        return Err(DiagnosticError::new(
            ErrorDomain::DATA_PLANE,
            ErrorCode::DEVICE_MISMATCH,
            format!(
                "Expected CPU FieldBuffer for smoothing, got {:?}",
                elem_field.device()
            ),
        ));
    }
    let num_elems = mesh.num_elements();
    let data = elem_field.as_f64_slice()?;
    let (n_tuples, n_comp) = infer_tuples_and_components(&elem_field.meta().shape, data.len())?;
    if n_tuples != num_elems {
        return Err(invalid_field_err(format!(
            "Element field '{}' has {} tuples, expected mesh.num_elements() = {}",
            elem_field.meta().name,
            n_tuples,
            num_elems
        )));
    }

    let num_nodes = mesh.num_nodes();
    let mut accum: BTreeMap<PropertyId, (Vec<f64>, Vec<usize>)> = BTreeMap::new();

    for block in &mesh.blocks {
        let entry = accum
            .entry(block.property_id)
            .or_insert_with(|| (vec![0.0; num_nodes * n_comp], vec![0usize; num_nodes]));
        let (sums, counts) = entry;

        for (local_idx, &eid) in block.elem_ids.iter().enumerate() {
            if eid.0 >= num_elems {
                return Err(invalid_field_err(format!(
                    "Element id {} out of bounds for field '{}'",
                    eid.0,
                    elem_field.meta().name
                )));
            }
            let e_slice = &data[eid.0 * n_comp..(eid.0 + 1) * n_comp];
            for &nid in block.nodes_of(local_idx) {
                counts[nid.0] += 1;
                let dst = &mut sums[nid.0 * n_comp..(nid.0 + 1) * n_comp];
                for c in 0..n_comp {
                    dst[c] += e_slice[c];
                }
            }
        }
    }

    let mut result = BTreeMap::new();
    for (prop_id, (mut sums, counts)) in accum {
        let mut mask = vec![0.0; num_nodes];
        for n in 0..num_nodes {
            if counts[n] > 0 {
                mask[n] = 1.0;
                let inv = 1.0 / (counts[n] as f64);
                for c in 0..n_comp {
                    sums[n * n_comp + c] *= inv;
                }
            }
        }
        let shape = if n_comp == 1 {
            vec![num_nodes]
        } else {
            vec![num_nodes, n_comp]
        };
        let smoothed_name = format!("{}_smoothed_prop_{}", elem_field.meta().name, prop_id.0);
        let loc_tag = LocationTag::new(format!("{LOC_NODE_SMOOTHED}:prop_{}", prop_id.0));
        let field = FieldBuffer::new_f64(
            smoothed_name,
            shape,
            loc_tag.clone(),
            elem_field.meta().units.clone(),
            sums,
        )?;
        let valid_node_mask = FieldBuffer::new_f64(
            format!("{}_mask_prop_{}", elem_field.meta().name, prop_id.0),
            vec![num_nodes],
            loc_tag,
            None,
            mask,
        )?;
        result.insert(
            prop_id,
            PropertySmoothedField {
                property_id: prop_id,
                field,
                valid_node_mask,
            },
        );
    }

    Ok(result)
}

/// Pluggable Binary Base64 / zlib VTU + PVD exporter (`io.export_vtu`).
#[derive(Debug, Clone)]
pub struct VtuPvdSink {
    config: VtuPvdConfig,
    mesh: MeshIR,
    datasets: BTreeMap<DatasetKey, DatasetRecord>,
    step_timesteps: BTreeMap<DatasetKey, f64>,
    written_entries: Vec<PvdEntry>,
}

impl VtuPvdSink {
    pub fn new(mesh: MeshIR, config: VtuPvdConfig) -> KernelResult<Self> {
        mesh.validate()?;
        Ok(Self {
            config,
            mesh,
            datasets: BTreeMap::new(),
            step_timesteps: BTreeMap::new(),
            written_entries: Vec::new(),
        })
    }

    pub fn config(&self) -> &VtuPvdConfig {
        &self.config
    }

    pub fn mesh(&self) -> &MeshIR {
        &self.mesh
    }

    /// Overrides the PVD `timestep` attribute for a given `(branch_id, subcase_id, step_id)`.
    pub fn set_timestep(&mut self, branch_id: impl Into<String>, subcase_id: u32, step_id: u32, timestep: f64) {
        self.step_timesteps.insert(
            DatasetKey {
                branch_id: branch_id.into(),
                subcase_id,
                step_id,
            },
            timestep,
        );
    }

    /// Writes a per-property smoothed nodal field derived from an `ElementCenter` field,
    /// storing each `PropertyId` group separately so material boundaries are never smoothed across.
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

    /// Returns the path of the `.pvd` collection file.
    pub fn pvd_path(&self) -> PathBuf {
        self.config
            .output_dir
            .join(format!("{}.pvd", sanitize_filename_component(&self.config.collection_name)))
    }

    /// Returns metadata for all `.vtu` datasets written during the last `flush()`.
    pub fn written_entries(&self) -> &[PvdEntry] {
        &self.written_entries
    }

    fn write_single_vtu(&self, key: &DatasetKey, record: &DatasetRecord, path: &Path) -> KernelResult<()> {
        let xml_bytes = self.render_vtu_bytes(key, record)?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| fs_err(parent.display().to_string(), e))?;
        }
        fs::write(path, &xml_bytes).map_err(|e| fs_err(path.display().to_string(), e))?;
        Ok(())
    }

    fn render_vtu_bytes(&self, key: &DatasetKey, record: &DatasetRecord) -> KernelResult<Vec<u8>> {
        let num_points = self.mesh.num_nodes();
        let ordered_elems = self.ordered_elements()?;
        let num_cells = ordered_elems.len();

        let mut writer = Writer::new_with_indent(Vec::new(), ' ', 2);
        writer
            .write_event(XmlEvent::Decl(BytesDecl::new("1.0", Some("UTF-8"), None)))
            .map_err(|e| xml_err(e.to_string()))?;

        // <VTKFile ...>
        let mut vtk_file = BytesStart::new("VTKFile");
        vtk_file.push_attribute(("type", "UnstructuredGrid"));
        vtk_file.push_attribute(("version", "0.1"));
        vtk_file.push_attribute(("byte_order", "LittleEndian"));
        vtk_file.push_attribute(("header_type", "UInt32"));
        if matches!(self.config.compression, VtuCompression::Zlib { .. }) {
            vtk_file.push_attribute(("compressor", "vtkZLibDataCompressor"));
        }
        writer
            .write_event(XmlEvent::Start(vtk_file))
            .map_err(|e| xml_err(e.to_string()))?;

        // <UnstructuredGrid>
        writer
            .write_event(XmlEvent::Start(BytesStart::new("UnstructuredGrid")))
            .map_err(|e| xml_err(e.to_string()))?;

        // Partition GaussPoint / ElementCorner arrays into CellData (only when tuple count is
        // evenly divisible by num_cells, so mixed-topology meshes never split tensors across cells)
        // vs FieldData (preserving exact flat layout).
        let mut cell_extra_raw: Vec<(String, FieldBuffer, usize)> = Vec::new();
        let mut field_data_extra: Vec<(String, FieldBuffer)> = Vec::new();

        for (name, buf) in &record.gauss_point_raw {
            let (tuples, ncomp) = infer_tuples_and_components(&buf.meta().shape, buf.len())?;
            let emitted_name = if record.cell_data_raw.contains_key(name) {
                format!("gauss_raw__{name}")
            } else {
                name.clone()
            };
            if num_cells > 0 && tuples % num_cells == 0 {
                let cell_ncomp = (tuples / num_cells).checked_mul(ncomp).ok_or_else(|| {
                    DiagnosticError::new(
                        ErrorDomain::DATA_PLANE,
                        ErrorCode::INDEX_OVERFLOW,
                        "VTU GaussPoint CellData component count overflow",
                    )
                })?;
                cell_extra_raw.push((emitted_name, buf.clone(), cell_ncomp.max(1)));
            } else {
                field_data_extra.push((emitted_name, buf.clone()));
            }
        }
        for (name, buf) in &record.element_corner_raw {
            let (tuples, ncomp) = infer_tuples_and_components(&buf.meta().shape, buf.len())?;
            let emitted_name = if record.cell_data_raw.contains_key(name)
                || record.gauss_point_raw.contains_key(name)
            {
                format!("corner_raw__{name}")
            } else {
                name.clone()
            };
            if num_cells > 0 && tuples % num_cells == 0 {
                let cell_ncomp = (tuples / num_cells).checked_mul(ncomp).ok_or_else(|| {
                    DiagnosticError::new(
                        ErrorDomain::DATA_PLANE,
                        ErrorCode::INDEX_OVERFLOW,
                        "VTU ElementCorner CellData component count overflow",
                    )
                })?;
                cell_extra_raw.push((emitted_name, buf.clone(), cell_ncomp.max(1)));
            } else {
                field_data_extra.push((emitted_name, buf.clone()));
            }
        }

        // <FieldData> (child of <UnstructuredGrid>, carrying Global fields, provenance, and
        // non-uniform raw Gauss-point fields).
        writer
            .write_event(XmlEvent::Start(BytesStart::new("FieldData")))
            .map_err(|e| xml_err(e.to_string()))?;
        write_scalar_i64_field_data(&mut writer, "subcase_id", i64::from(key.subcase_id), self.config.compression)?;
        write_scalar_i64_field_data(&mut writer, "step_id", i64::from(key.step_id), self.config.compression)?;
        for (name, buf) in &record.field_data {
            let (tuples, ncomp) = infer_tuples_and_components(&buf.meta().shape, buf.len())?;
            write_field_buffer_array(
                &mut writer,
                name,
                buf,
                ncomp,
                Some(tuples),
                self.config.compression,
            )?;
        }
        for (name, buf) in &field_data_extra {
            let (tuples, ncomp) = infer_tuples_and_components(&buf.meta().shape, buf.len())?;
            write_field_buffer_array(
                &mut writer,
                name,
                buf,
                ncomp,
                Some(tuples),
                self.config.compression,
            )?;
        }
        writer
            .write_event(XmlEvent::End(BytesEnd::new("FieldData")))
            .map_err(|e| xml_err(e.to_string()))?;

        // <Piece NumberOfPoints="N" NumberOfCells="M">
        let mut piece = BytesStart::new("Piece");
        let npts_s = num_points.to_string();
        let ncells_s = num_cells.to_string();
        piece.push_attribute(("NumberOfPoints", npts_s.as_str()));
        piece.push_attribute(("NumberOfCells", ncells_s.as_str()));
        writer
            .write_event(XmlEvent::Start(piece))
            .map_err(|e| xml_err(e.to_string()))?;

        // <PointData> strictly inside <Piece>
        writer
            .write_event(XmlEvent::Start(BytesStart::new("PointData")))
            .map_err(|e| xml_err(e.to_string()))?;
        if self.config.include_external_ids {
            let ext_nodes: Vec<i64> = (0..num_points)
                .map(|i| {
                    self.mesh
                        .external_ids
                        .external_node_id(NodeId(i))
                        .unwrap_or((i + 1) as i64)
                })
                .collect();
            write_i64_data_array(
                &mut writer,
                "external_node_id",
                1,
                None,
                &ext_nodes,
                self.config.compression,
            )?;
        }
        for (name, buf) in &record.point_data {
            let (_, ncomp) = infer_tuples_and_components(&buf.meta().shape, buf.len())?;
            write_field_buffer_array(&mut writer, name, buf, ncomp, None, self.config.compression)?;
        }
        for (name, buf) in &record.smoothed_point_data {
            let (_, ncomp) = infer_tuples_and_components(&buf.meta().shape, buf.len())?;
            let emitted_name = if record.point_data.contains_key(name) {
                format!("smoothed__{name}")
            } else {
                name.clone()
            };
            write_field_buffer_array(
                &mut writer,
                &emitted_name,
                buf,
                ncomp,
                None,
                self.config.compression,
            )?;
        }
        writer
            .write_event(XmlEvent::End(BytesEnd::new("PointData")))
            .map_err(|e| xml_err(e.to_string()))?;

        // <CellData> strictly inside <Piece>
        writer
            .write_event(XmlEvent::Start(BytesStart::new("CellData")))
            .map_err(|e| xml_err(e.to_string()))?;
        if self.config.include_external_ids {
            let ext_elems: Vec<i64> = ordered_elems
                .iter()
                .enumerate()
                .map(|(idx, e)| {
                    self.mesh
                        .external_ids
                        .external_elem_id(e.elem_id)
                        .unwrap_or((idx + 1) as i64)
                })
                .collect();
            write_i64_data_array(
                &mut writer,
                "external_elem_id",
                1,
                None,
                &ext_elems,
                self.config.compression,
            )?;
        }
        let prop_ids: Vec<u32> = ordered_elems.iter().map(|e| e.property_id.0).collect();
        write_u32_data_array(
            &mut writer,
            "property_id",
            1,
            &prop_ids,
            self.config.compression,
        )?;
        for (name, buf) in &record.cell_data_raw {
            let (_, ncomp) = infer_tuples_and_components(&buf.meta().shape, buf.len())?;
            write_field_buffer_array(&mut writer, name, buf, ncomp, None, self.config.compression)?;
        }
        for (name, buf, ncomp) in &cell_extra_raw {
            write_field_buffer_array(&mut writer, name, buf, *ncomp, None, self.config.compression)?;
        }
        writer
            .write_event(XmlEvent::End(BytesEnd::new("CellData")))
            .map_err(|e| xml_err(e.to_string()))?;

        // <Points> strictly inside <Piece>
        writer
            .write_event(XmlEvent::Start(BytesStart::new("Points")))
            .map_err(|e| xml_err(e.to_string()))?;
        let mut flat_coords = Vec::with_capacity(num_points * 3);
        for c in &self.mesh.coords {
            flat_coords.extend_from_slice(c);
        }
        write_f64_data_array(
            &mut writer,
            "Points",
            3,
            None,
            &flat_coords,
            self.config.compression,
        )?;
        writer
            .write_event(XmlEvent::End(BytesEnd::new("Points")))
            .map_err(|e| xml_err(e.to_string()))?;

        // <Cells> strictly inside <Piece>
        writer
            .write_event(XmlEvent::Start(BytesStart::new("Cells")))
            .map_err(|e| xml_err(e.to_string()))?;
        let mut connectivity: Vec<i64> = Vec::new();
        let mut offsets: Vec<i64> = Vec::with_capacity(num_cells);
        let mut types: Vec<u8> = Vec::with_capacity(num_cells);
        let mut running_offset = 0i64;
        for elem in &ordered_elems {
            for &nid in &elem.nodes {
                let idx = i64::try_from(nid.0).map_err(|_| {
                    DiagnosticError::new(
                        ErrorDomain::DATA_PLANE,
                        ErrorCode::INDEX_OVERFLOW,
                        format!("Node index {} overflows i64 in VTU connectivity", nid.0),
                    )
                })?;
                connectivity.push(idx);
            }
            running_offset += elem.nodes.len() as i64;
            offsets.push(running_offset);
            types.push(elem.cell_type.vtk_cell_type_id());
        }
        write_i64_data_array(
            &mut writer,
            "connectivity",
            1,
            None,
            &connectivity,
            self.config.compression,
        )?;
        write_i64_data_array(
            &mut writer,
            "offsets",
            1,
            None,
            &offsets,
            self.config.compression,
        )?;
        write_u8_data_array(&mut writer, "types", 1, &types, self.config.compression)?;
        writer
            .write_event(XmlEvent::End(BytesEnd::new("Cells")))
            .map_err(|e| xml_err(e.to_string()))?;

        // </Piece>
        writer
            .write_event(XmlEvent::End(BytesEnd::new("Piece")))
            .map_err(|e| xml_err(e.to_string()))?;
        // </UnstructuredGrid>
        writer
            .write_event(XmlEvent::End(BytesEnd::new("UnstructuredGrid")))
            .map_err(|e| xml_err(e.to_string()))?;
        // </VTKFile>
        writer
            .write_event(XmlEvent::End(BytesEnd::new("VTKFile")))
            .map_err(|e| xml_err(e.to_string()))?;

        Ok(writer.into_inner())
    }

    fn write_pvd(&self, entries: &[PvdEntry]) -> KernelResult<()> {
        let mut writer = Writer::new_with_indent(Vec::new(), ' ', 2);
        writer
            .write_event(XmlEvent::Decl(BytesDecl::new("1.0", Some("UTF-8"), None)))
            .map_err(|e| xml_err(e.to_string()))?;

        let mut vtk_file = BytesStart::new("VTKFile");
        vtk_file.push_attribute(("type", "Collection"));
        vtk_file.push_attribute(("version", "0.1"));
        vtk_file.push_attribute(("byte_order", "LittleEndian"));
        writer
            .write_event(XmlEvent::Start(vtk_file))
            .map_err(|e| xml_err(e.to_string()))?;

        writer
            .write_event(XmlEvent::Start(BytesStart::new("Collection")))
            .map_err(|e| xml_err(e.to_string()))?;

        for entry in entries {
            let mut ds = BytesStart::new("DataSet");
            let ts = format!("{}", entry.timestep);
            let part = entry.part.to_string();
            let locations = entry.locations.join(",");
            ds.push_attribute(("timestep", ts.as_str()));
            ds.push_attribute(("group", entry.group.as_str()));
            ds.push_attribute(("part", part.as_str()));
            ds.push_attribute(("name", locations.as_str()));
            ds.push_attribute(("file", entry.relative_file.as_str()));
            writer
                .write_event(XmlEvent::Empty(ds))
                .map_err(|e| xml_err(e.to_string()))?;
        }

        writer
            .write_event(XmlEvent::End(BytesEnd::new("Collection")))
            .map_err(|e| xml_err(e.to_string()))?;
        writer
            .write_event(XmlEvent::End(BytesEnd::new("VTKFile")))
            .map_err(|e| xml_err(e.to_string()))?;

        let pvd_path = self.pvd_path();
        if let Some(parent) = pvd_path.parent() {
            fs::create_dir_all(parent).map_err(|e| fs_err(parent.display().to_string(), e))?;
        }
        fs::write(&pvd_path, writer.into_inner())
            .map_err(|e| fs_err(pvd_path.display().to_string(), e))?;
        Ok(())
    }

    fn ordered_elements(&self) -> KernelResult<Vec<OrderedElem>> {
        let mut elems = Vec::with_capacity(self.mesh.num_elements());
        for block in &self.mesh.blocks {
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
        Ok(elems)
    }
}

struct OrderedElem {
    elem_id: ElemId,
    property_id: PropertyId,
    cell_type: CellType,
    nodes: Vec<NodeId>,
}

impl ResultSink for VtuPvdSink {
    fn id(&self) -> &str {
        IO_EXPORT_VTU_ID
    }

    fn write_field(&mut self, key: &ResultKey, field: &FieldBuffer) -> KernelResult<()> {
        if field.device() != DeviceKind::Cpu {
            return Err(DiagnosticError::new(
                ErrorDomain::DATA_PLANE,
                ErrorCode::DEVICE_MISMATCH,
                format!(
                    "VtuPvdSink requires CPU FieldBuffer, got {:?}",
                    field.device()
                ),
            ));
        }

        let dkey = DatasetKey {
            branch_id: key.branch_id.clone(),
            subcase_id: key.subcase_id,
            step_id: key.step_id,
        };
        let record = self.datasets.entry(dkey).or_default();
        let loc = key.location.as_str();
        record.locations.insert(loc.to_string());

        let name = field.meta().name.clone();
        let num_nodes = self.mesh.num_nodes();
        let num_elems = self.mesh.num_elements();

        if loc == LOC_NODE {
            let (tuples, _) = infer_tuples_and_components(&field.meta().shape, field.len())?;
            if tuples != num_nodes {
                return Err(invalid_field_err(format!(
                    "Nodal field '{}' has {} tuples, expected mesh.num_nodes() = {}",
                    name, tuples, num_nodes
                )));
            }
            if record.smoothed_point_data.contains_key(&name) {
                return Err(invalid_field_err(format!(
                    "Field name '{}' collides with an already recorded smoothed nodal field",
                    name
                )));
            }
            record.point_data.insert(name, field.clone());
        } else if loc == LOC_NODE_SMOOTHED
            || loc.starts_with(&format!("{LOC_NODE_SMOOTHED}:"))
            || loc.starts_with("Node:prop_")
        {
            let (tuples, _) = infer_tuples_and_components(&field.meta().shape, field.len())?;
            if tuples != num_nodes {
                return Err(invalid_field_err(format!(
                    "Smoothed nodal field '{}' has {} tuples, expected mesh.num_nodes() = {}",
                    name, tuples, num_nodes
                )));
            }
            // Keep smoothed nodal fields strictly separated from raw Node / Cell / Gauss names.
            let target_name = if record.point_data.contains_key(&name)
                || record.cell_data_raw.contains_key(&name)
                || record.gauss_point_raw.contains_key(&name)
            {
                format!("{name}__{}", sanitize_filename_component(loc))
            } else {
                name
            };
            record.smoothed_point_data.insert(target_name, field.clone());
        } else if loc == LOC_ELEMENT_CENTER {
            let (tuples, _) = infer_tuples_and_components(&field.meta().shape, field.len())?;
            if tuples != num_elems {
                return Err(invalid_field_err(format!(
                    "ElementCenter field '{}' has {} tuples, expected mesh.num_elements() = {}",
                    name, tuples, num_elems
                )));
            }
            record.cell_data_raw.insert(name, field.clone());
        } else if loc == LOC_GAUSS_POINT {
            // Stored in dedicated raw Gauss-point bucket; render-time collision checks guarantee
            // order-independent separation from ElementCenter and smoothed nodal fields.
            record.gauss_point_raw.insert(name, field.clone());
        } else if loc == LOC_ELEMENT_CORNER {
            record.element_corner_raw.insert(name, field.clone());
        } else if loc == LOC_GLOBAL || !loc.is_empty() {
            record.field_data.insert(name, field.clone());
        } else {
            return Err(invalid_field_err("ResultKey location tag must not be empty"));
        }

        Ok(())
    }

    fn flush(&mut self) -> KernelResult<()> {
        fs::create_dir_all(&self.config.output_dir)
            .map_err(|e| fs_err(self.config.output_dir.display().to_string(), e))?;
        let vtu_dir = self.config.output_dir.join("vtu");
        fs::create_dir_all(&vtu_dir).map_err(|e| fs_err(vtu_dir.display().to_string(), e))?;

        let mut group_to_part: BTreeMap<(String, u32), usize> = BTreeMap::new();
        let mut entries = Vec::with_capacity(self.datasets.len());

        for (dkey, record) in &self.datasets {
            let next_part = group_to_part.len();
            let part = *group_to_part
                .entry((dkey.branch_id.clone(), dkey.subcase_id))
                .or_insert(next_part);
            let group = format!("branch={}/subcase={}", dkey.branch_id, dkey.subcase_id);
            let filename = format!(
                "{}_sc{}_step{}.vtu",
                sanitize_filename_component(&dkey.branch_id),
                dkey.subcase_id,
                dkey.step_id
            );
            let relative_file = format!("vtu/{filename}");
            let full_path = vtu_dir.join(&filename);

            self.write_single_vtu(dkey, record, &full_path)?;

            let timestep = self
                .step_timesteps
                .get(dkey)
                .copied()
                .unwrap_or(f64::from(dkey.step_id));
            entries.push(PvdEntry {
                branch_id: dkey.branch_id.clone(),
                subcase_id: dkey.subcase_id,
                step_id: dkey.step_id,
                locations: record.locations.iter().cloned().collect(),
                timestep,
                group,
                part,
                relative_file,
                full_path,
            });
        }

        self.write_pvd(&entries)?;
        self.written_entries = entries;
        Ok(())
    }
}

pub(crate) fn infer_tuples_and_components(shape: &[usize], total_len: usize) -> KernelResult<(usize, usize)> {
    match shape {
        [] => {
            if total_len == 1 {
                Ok((1, 1))
            } else {
                Ok((total_len, 1))
            }
        }
        [n] => Ok((*n, 1)),
        [n, rest @ ..] => {
            let mut ncomp = 1usize;
            for &d in rest {
                ncomp = ncomp.checked_mul(d).ok_or_else(|| {
                    DiagnosticError::new(
                        ErrorDomain::DATA_PLANE,
                        ErrorCode::INDEX_OVERFLOW,
                        "FieldBuffer component product overflow",
                    )
                })?;
            }
            Ok((*n, ncomp))
        }
    }
}

fn write_field_buffer_array(
    writer: &mut Writer<Vec<u8>>,
    name: &str,
    buf: &FieldBuffer,
    ncomp: usize,
    number_of_tuples: Option<usize>,
    compression: VtuCompression,
) -> KernelResult<()> {
    match buf.meta().dtype {
        DType::F64 => {
            let data = buf.as_f64_slice()?;
            write_f64_data_array(writer, name, ncomp, number_of_tuples, data, compression)
        }
        DType::Usize => {
            let data = buf.as_usize_slice()?;
            let i64s: Vec<i64> = data
                .iter()
                .map(|&v| {
                    i64::try_from(v).map_err(|_| {
                        DiagnosticError::new(
                            ErrorDomain::DATA_PLANE,
                            ErrorCode::INDEX_OVERFLOW,
                            format!("usize value {v} overflows i64 in VTU field '{name}'"),
                        )
                    })
                })
                .collect::<KernelResult<Vec<_>>>()?;
            write_i64_data_array(writer, name, ncomp, number_of_tuples, &i64s, compression)
        }
    }
}

fn write_scalar_i64_field_data(
    writer: &mut Writer<Vec<u8>>,
    name: &str,
    value: i64,
    compression: VtuCompression,
) -> KernelResult<()> {
    write_i64_data_array(writer, name, 1, Some(1), &[value], compression)
}

fn write_f64_data_array(
    writer: &mut Writer<Vec<u8>>,
    name: &str,
    ncomp: usize,
    number_of_tuples: Option<usize>,
    values: &[f64],
    compression: VtuCompression,
) -> KernelResult<()> {
    let mut raw = Vec::with_capacity(values.len() * 8);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    write_binary_data_array(writer, "Float64", name, ncomp, number_of_tuples, &raw, compression)
}

fn write_i64_data_array(
    writer: &mut Writer<Vec<u8>>,
    name: &str,
    ncomp: usize,
    number_of_tuples: Option<usize>,
    values: &[i64],
    compression: VtuCompression,
) -> KernelResult<()> {
    let mut raw = Vec::with_capacity(values.len() * 8);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    write_binary_data_array(writer, "Int64", name, ncomp, number_of_tuples, &raw, compression)
}

fn write_u32_data_array(
    writer: &mut Writer<Vec<u8>>,
    name: &str,
    ncomp: usize,
    values: &[u32],
    compression: VtuCompression,
) -> KernelResult<()> {
    let mut raw = Vec::with_capacity(values.len() * 4);
    for &v in values {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    write_binary_data_array(writer, "UInt32", name, ncomp, None, &raw, compression)
}

fn write_u8_data_array(
    writer: &mut Writer<Vec<u8>>,
    name: &str,
    ncomp: usize,
    values: &[u8],
    compression: VtuCompression,
) -> KernelResult<()> {
    write_binary_data_array(writer, "UInt8", name, ncomp, None, values, compression)
}

fn write_binary_data_array(
    writer: &mut Writer<Vec<u8>>,
    vtk_type: &str,
    name: &str,
    ncomp: usize,
    number_of_tuples: Option<usize>,
    raw_bytes: &[u8],
    compression: VtuCompression,
) -> KernelResult<()> {
    let encoded = encode_vtk_bytes(raw_bytes, compression)?;
    let mut elem = BytesStart::new("DataArray");
    elem.push_attribute(("type", vtk_type));
    elem.push_attribute(("Name", name));
    let ncomp_s = ncomp.to_string();
    elem.push_attribute(("NumberOfComponents", ncomp_s.as_str()));
    let tuples_s;
    if let Some(nt) = number_of_tuples {
        tuples_s = nt.to_string();
        elem.push_attribute(("NumberOfTuples", tuples_s.as_str()));
    }
    elem.push_attribute(("format", "binary"));
    writer
        .write_event(XmlEvent::Start(elem))
        .map_err(|e| xml_err(e.to_string()))?;
    writer
        .write_event(XmlEvent::Text(BytesText::new(&encoded)))
        .map_err(|e| xml_err(e.to_string()))?;
    writer
        .write_event(XmlEvent::End(BytesEnd::new("DataArray")))
        .map_err(|e| xml_err(e.to_string()))?;
    Ok(())
}
