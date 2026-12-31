//! Self-Contained Hierarchical Compressed Binary Result Archive (`.rres` — HDF5-style
//! Group/Dataset Container, `plugin-io::archive`).
//!
//! Zero external C HDF5 dependency (`--no-default-features` clean):
//! - Binary container header: `RRES0001` (8 bytes) + `manifest_offset: u64` + `manifest_len: u64`
//! - Zlib-compressed float64 / u32 / i64 / bytes datasets stored under hierarchical paths
//!   (e.g. `mesh/coords`, `step_001/nodal/displacement`, `step_001/elem/von_mises`)
//! - Per-dataset FNV-1a 64-bit integrity checksum verified automatically on read
//! - Structured JSON manifest directory supporting arbitrary attributes & metadata.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

use flate2::read::ZlibDecoder;
use flate2::write::ZlibEncoder;
use flate2::Compression;
use kernel::data_plane::FieldBuffer;
use kernel::telemetry::{DiagnosticError, KernelResult};
use serde::{Deserialize, Serialize};

use crate::error::DOMAIN_IO;

fn io_error(code: &str, msg: impl Into<String>) -> DiagnosticError {
    DiagnosticError::new(DOMAIN_IO, code, msg)
}

/// Plugin ID for the binary hierarchical result archive exporter/reader.
pub const IO_ARCHIVE_RRES_ID: &str = "io.archive_rres";

const MAGIC: &[u8; 8] = b"RRES0001";

/// Dataset element storage type inside a `.rres` archive.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ArchiveDType {
    F64,
    U32,
    I64,
    Bytes,
}

/// Directory entry for one dataset in the `.rres` manifest.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchiveDatasetEntry {
    pub path: String,
    pub dtype: ArchiveDType,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub compressed_len: u64,
    pub uncompressed_len: u64,
    pub fnv1a_64: u64,
    #[serde(default)]
    pub attrs: BTreeMap<String, serde_json::Value>,
}

/// Root manifest written at the end of a `.rres` archive.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ArchiveManifest {
    pub format_version: u32,
    pub attrs: BTreeMap<String, serde_json::Value>,
    pub datasets: BTreeMap<String, ArchiveDatasetEntry>,
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Streaming writer for `.rres` hierarchical compressed binary archives.
pub struct RresArchiveWriter {
    writer: BufWriter<File>,
    cursor: u64,
    manifest: ArchiveManifest,
}

impl RresArchiveWriter {
    pub fn create(path: impl AsRef<Path>) -> KernelResult<Self> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| io_error("ARCHIVE_CREATE", format!("create dir failed: {e}")))?;
            }
        }
        let file = File::create(p)
            .map_err(|e| io_error("ARCHIVE_CREATE", format!("create {} failed: {e}", p.display())))?;
        let mut writer = BufWriter::new(file);
        // Reserve 24-byte header: MAGIC(8) + manifest_offset(8) + manifest_len(8)
        writer
            .write_all(MAGIC)
            .and_then(|_| writer.write_all(&0u64.to_le_bytes()))
            .and_then(|_| writer.write_all(&0u64.to_le_bytes()))
            .map_err(|e| io_error("ARCHIVE_WRITE", format!("header write failed: {e}")))?;
        Ok(Self {
            writer,
            cursor: 24,
            manifest: ArchiveManifest {
                format_version: 1,
                attrs: BTreeMap::new(),
                datasets: BTreeMap::new(),
            },
        })
    }

    /// Sets a root-level attribute on the archive manifest.
    pub fn set_attr(&mut self, key: impl Into<String>, value: serde_json::Value) {
        self.manifest.attrs.insert(key.into(), value);
    }

    /// Writes a zlib-compressed `f64` tensor dataset under `dataset_path`.
    pub fn write_f64(
        &mut self,
        dataset_path: impl Into<String>,
        shape: Vec<usize>,
        values: &[f64],
        attrs: BTreeMap<String, serde_json::Value>,
    ) -> KernelResult<()> {
        let mut raw = Vec::with_capacity(values.len() * 8);
        for &v in values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.write_raw(dataset_path.into(), ArchiveDType::F64, shape, &raw, attrs)
    }

    /// Writes a zlib-compressed `u32` tensor dataset under `dataset_path`.
    pub fn write_u32(
        &mut self,
        dataset_path: impl Into<String>,
        shape: Vec<usize>,
        values: &[u32],
        attrs: BTreeMap<String, serde_json::Value>,
    ) -> KernelResult<()> {
        let mut raw = Vec::with_capacity(values.len() * 4);
        for &v in values {
            raw.extend_from_slice(&v.to_le_bytes());
        }
        self.write_raw(dataset_path.into(), ArchiveDType::U32, shape, &raw, attrs)
    }

    /// Writes a [`FieldBuffer`] directly into the archive preserving shape, location, and units.
    pub fn write_field_buffer(
        &mut self,
        dataset_path: impl Into<String>,
        field: &FieldBuffer,
    ) -> KernelResult<()> {
        let vals = field.as_f64_slice()?;
        let meta = field.meta();
        let mut attrs = BTreeMap::new();
        attrs.insert("name".into(), serde_json::json!(meta.name));
        attrs.insert("location".into(), serde_json::json!(meta.location.as_str()));
        if let Some(ref u) = meta.units {
            attrs.insert("units".into(), serde_json::json!(u));
        }
        self.write_f64(dataset_path, meta.shape.clone(), vals, attrs)
    }

    fn write_raw(
        &mut self,
        path: String,
        dtype: ArchiveDType,
        shape: Vec<usize>,
        raw: &[u8],
        attrs: BTreeMap<String, serde_json::Value>,
    ) -> KernelResult<()> {
        let checksum = fnv1a_64(raw);
        let mut enc = ZlibEncoder::new(Vec::new(), Compression::default());
        enc.write_all(raw)
            .map_err(|e| io_error("ARCHIVE_COMPRESS", format!("zlib compress failed: {e}")))?;
        let comp = enc
            .finish()
            .map_err(|e| io_error("ARCHIVE_COMPRESS", format!("zlib finish failed: {e}")))?;

        let offset = self.cursor;
        self.writer
            .write_all(&comp)
            .map_err(|e| io_error("ARCHIVE_WRITE", format!("dataset write failed: {e}")))?;
        self.cursor += comp.len() as u64;

        self.manifest.datasets.insert(
            path.clone(),
            ArchiveDatasetEntry {
                path,
                dtype,
                shape,
                offset,
                compressed_len: comp.len() as u64,
                uncompressed_len: raw.len() as u64,
                fnv1a_64: checksum,
                attrs,
            },
        );
        Ok(())
    }

    /// Finalizes the archive by writing the manifest and backpatching the 24-byte header.
    pub fn finish(mut self) -> KernelResult<ArchiveManifest> {
        let manifest_bytes = serde_json::to_vec(&self.manifest)
            .map_err(|e| io_error("ARCHIVE_MANIFEST", format!("serialize manifest failed: {e}")))?;
        let manifest_offset = self.cursor;
        let manifest_len = manifest_bytes.len() as u64;
        self.writer
            .write_all(&manifest_bytes)
            .map_err(|e| io_error("ARCHIVE_WRITE", format!("write manifest failed: {e}")))?;
        self.writer
            .flush()
            .map_err(|e| io_error("ARCHIVE_WRITE", format!("flush failed: {e}")))?;

        let mut file = self
            .writer
            .into_inner()
            .map_err(|e| io_error("ARCHIVE_WRITE", format!("into_inner failed: {e}")))?;
        file.seek(SeekFrom::Start(8))
            .and_then(|_| file.write_all(&manifest_offset.to_le_bytes()))
            .and_then(|_| file.write_all(&manifest_len.to_le_bytes()))
            .and_then(|_| file.flush())
            .map_err(|e| io_error("ARCHIVE_WRITE", format!("header patch failed: {e}")))?;
        Ok(self.manifest)
    }
}

/// Random-access reader for `.rres` hierarchical compressed binary archives.
pub struct RresArchiveReader {
    reader: BufReader<File>,
    manifest: ArchiveManifest,
}

impl RresArchiveReader {
    pub fn open(path: impl AsRef<Path>) -> KernelResult<Self> {
        let p = path.as_ref();
        let file = File::open(p)
            .map_err(|e| io_error("ARCHIVE_OPEN", format!("open {} failed: {e}", p.display())))?;
        let mut reader = BufReader::new(file);
        let mut hdr = [0u8; 24];
        reader
            .read_exact(&mut hdr)
            .map_err(|e| io_error("ARCHIVE_READ", format!("header read failed: {e}")))?;
        if &hdr[0..8] != MAGIC {
            return Err(io_error("ARCHIVE_MAGIC", "Invalid .rres archive magic bytes"));
        }
        let manifest_offset = u64::from_le_bytes(hdr[8..16].try_into().unwrap());
        let manifest_len = u64::from_le_bytes(hdr[16..24].try_into().unwrap());
        reader
            .seek(SeekFrom::Start(manifest_offset))
            .map_err(|e| io_error("ARCHIVE_READ", format!("seek manifest failed: {e}")))?;
        let mut mbytes = vec![0u8; manifest_len as usize];
        reader
            .read_exact(&mut mbytes)
            .map_err(|e| io_error("ARCHIVE_READ", format!("read manifest failed: {e}")))?;
        let manifest: ArchiveManifest = serde_json::from_slice(&mbytes)
            .map_err(|e| io_error("ARCHIVE_MANIFEST", format!("parse manifest failed: {e}")))?;
        Ok(Self { reader, manifest })
    }

    pub fn manifest(&self) -> &ArchiveManifest {
        &self.manifest
    }

    /// Reads and checksum-verifies an `f64` dataset at `dataset_path`.
    pub fn read_f64(&mut self, dataset_path: &str) -> KernelResult<(Vec<usize>, Vec<f64>)> {
        let entry = self
            .manifest
            .datasets
            .get(dataset_path)
            .ok_or_else(|| io_error("ARCHIVE_MISSING", format!("Missing dataset {dataset_path:?}")))?
            .clone();
        if entry.dtype != ArchiveDType::F64 {
            return Err(io_error(
                "ARCHIVE_DTYPE",
                format!("Dataset {dataset_path:?} is {:?}, expected F64", entry.dtype),
            ));
        }
        let raw = self.read_raw(&entry)?;
        if raw.len() % 8 != 0 {
            return Err(io_error("ARCHIVE_CORRUPT", "F64 dataset byte length not divisible by 8"));
        }
        let vals: Vec<f64> = raw
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Ok((entry.shape, vals))
    }

    /// Reads and checksum-verifies a `u32` dataset at `dataset_path`.
    pub fn read_u32(&mut self, dataset_path: &str) -> KernelResult<(Vec<usize>, Vec<u32>)> {
        let entry = self
            .manifest
            .datasets
            .get(dataset_path)
            .ok_or_else(|| io_error("ARCHIVE_MISSING", format!("Missing dataset {dataset_path:?}")))?
            .clone();
        if entry.dtype != ArchiveDType::U32 {
            return Err(io_error(
                "ARCHIVE_DTYPE",
                format!("Dataset {dataset_path:?} is {:?}, expected U32", entry.dtype),
            ));
        }
        let raw = self.read_raw(&entry)?;
        let vals: Vec<u32> = raw
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        Ok((entry.shape, vals))
    }

    fn read_raw(&mut self, entry: &ArchiveDatasetEntry) -> KernelResult<Vec<u8>> {
        self.reader
            .seek(SeekFrom::Start(entry.offset))
            .map_err(|e| io_error("ARCHIVE_READ", format!("seek dataset failed: {e}")))?;
        let mut comp = vec![0u8; entry.compressed_len as usize];
        self.reader
            .read_exact(&mut comp)
            .map_err(|e| io_error("ARCHIVE_READ", format!("read dataset failed: {e}")))?;
        let mut dec = ZlibDecoder::new(comp.as_slice());
        let mut raw = Vec::with_capacity(entry.uncompressed_len as usize);
        dec.read_to_end(&mut raw)
            .map_err(|e| io_error("ARCHIVE_DECOMPRESS", format!("zlib decompress failed: {e}")))?;
        if fnv1a_64(&raw) != entry.fnv1a_64 {
            return Err(io_error(
                "ARCHIVE_CHECKSUM",
                format!("Checksum mismatch for dataset {:?}", entry.path),
            ));
        }
        Ok(raw)
    }
}
