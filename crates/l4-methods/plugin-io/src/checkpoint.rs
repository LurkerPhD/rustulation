//! Lossless binary + JSON directory-backed checkpoint store (`io.checkpoint_dir`).
//!
//! Each snapshot is stored under `<root>/snap_<id>/` with:
//! - `metadata.json`: snapshot lineage, `VersionChain`, `RetentionPolicy`, tags, and per-buffer
//!   `FieldMeta` + byte length + 64-bit FNV-1a integrity checksum.
//! - `buf_<idx>_<name>.bin`: bit-exact little-endian raw bytes (`f64` IEEE-754 or `u64` indices).

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use kernel::data_plane::{DType, DeviceKind, FieldBuffer, FieldMeta};
use kernel::pass::VersionChain;
use kernel::session::{RetentionPolicy, SnapshotId};
use kernel::telemetry::{DiagnosticError, ErrorCode, ErrorDomain, KernelResult};
use serde::{Deserialize, Serialize};

use crate::error::{fs_err, sanitize_filename_component, IoPluginError};

/// Plugin identifier for the directory checkpoint store.
pub const IO_CHECKPOINT_DIR_ID: &str = "io.checkpoint_dir";

/// Per-buffer manifest entry persisted inside `metadata.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointBufferEntry {
    pub field_meta: FieldMeta,
    pub file_name: String,
    pub byte_len: usize,
    pub checksum_fnv64: u64,
}

/// Complete JSON metadata manifest for a persisted snapshot checkpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointMetadata {
    pub snapshot_id: SnapshotId,
    pub parent_id: Option<SnapshotId>,
    pub branch_id: String,
    pub label: String,
    pub versions: Option<VersionChain>,
    pub retention: RetentionPolicy,
    pub created_at_ms: u64,
    pub tags: BTreeMap<String, String>,
    pub buffers: Vec<CheckpointBufferEntry>,
}

/// Snapshot metadata bundled with its live `FieldBuffer` payloads.
#[derive(Debug, Clone)]
pub struct CheckpointBundle {
    pub metadata: CheckpointMetadata,
    pub buffers: Vec<FieldBuffer>,
}

impl CheckpointBundle {
    pub fn new(
        snapshot_id: SnapshotId,
        parent_id: Option<SnapshotId>,
        branch_id: impl Into<String>,
        label: impl Into<String>,
        buffers: Vec<FieldBuffer>,
    ) -> Self {
        Self {
            metadata: CheckpointMetadata {
                snapshot_id,
                parent_id,
                branch_id: branch_id.into(),
                label: label.into(),
                versions: None,
                retention: RetentionPolicy::KeepAll,
                created_at_ms: 0,
                tags: BTreeMap::new(),
                buffers: Vec::new(),
            },
            buffers,
        }
    }
}

/// Lossless directory-backed checkpoint persistence engine.
#[derive(Debug, Clone)]
pub struct DirectoryCheckpointStore {
    root_dir: PathBuf,
}

impl DirectoryCheckpointStore {
    pub fn new(root_dir: impl Into<PathBuf>) -> KernelResult<Self> {
        let root_dir = root_dir.into();
        fs::create_dir_all(&root_dir).map_err(|e| fs_err(root_dir.display().to_string(), e))?;
        Ok(Self { root_dir })
    }

    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    pub fn snapshot_dir(&self, snapshot_id: SnapshotId) -> PathBuf {
        self.root_dir.join(format!("snap_{}", snapshot_id.0))
    }

    pub fn exists(&self, snapshot_id: SnapshotId) -> bool {
        self.snapshot_dir(snapshot_id).join("metadata.json").is_file()
    }

    /// Saves a `CheckpointBundle` losslessly into `<root>/snap_<id>/`.
    pub fn save(&self, bundle: &CheckpointBundle) -> KernelResult<PathBuf> {
        let snap_dir = self.snapshot_dir(bundle.metadata.snapshot_id);
        if snap_dir.exists() {
            fs::remove_dir_all(&snap_dir)
                .map_err(|e| fs_err(snap_dir.display().to_string(), e))?;
        }
        fs::create_dir_all(&snap_dir).map_err(|e| fs_err(snap_dir.display().to_string(), e))?;

        let mut manifest = bundle.metadata.clone();
        manifest.buffers.clear();
        manifest.buffers.reserve(bundle.buffers.len());

        for (idx, buf) in bundle.buffers.iter().enumerate() {
            if buf.device() != DeviceKind::Cpu {
                return Err(DiagnosticError::new(
                    ErrorDomain::DATA_PLANE,
                    ErrorCode::DEVICE_MISMATCH,
                    format!(
                        "Checkpoint buffer '{}' is on unsupported device {:?}",
                        buf.meta().name,
                        buf.device()
                    ),
                ));
            }
            let bytes = serialize_field_buffer_bytes(buf)?;
            let checksum = fnv1a_64(&bytes);
            let file_name = format!(
                "buf_{idx:04}_{}.bin",
                sanitize_filename_component(&buf.meta().name)
            );
            let bin_path = snap_dir.join(&file_name);
            fs::write(&bin_path, &bytes).map_err(|e| fs_err(bin_path.display().to_string(), e))?;

            manifest.buffers.push(CheckpointBufferEntry {
                field_meta: buf.meta().clone(),
                file_name,
                byte_len: bytes.len(),
                checksum_fnv64: checksum,
            });
        }

        let meta_path = snap_dir.join("metadata.json");
        let meta_json = serde_json::to_string_pretty(&manifest).map_err(IoPluginError::from)?;
        fs::write(&meta_path, meta_json).map_err(|e| fs_err(meta_path.display().to_string(), e))?;
        Ok(snap_dir)
    }

    /// Reads only `metadata.json` for a snapshot without loading binary buffers.
    pub fn load_metadata(&self, snapshot_id: SnapshotId) -> KernelResult<CheckpointMetadata> {
        let meta_path = self.snapshot_dir(snapshot_id).join("metadata.json");
        if !meta_path.is_file() {
            return Err(IoPluginError::CheckpointNotFound {
                snapshot_id: snapshot_id.0,
            }
            .into());
        }
        let raw = fs::read_to_string(&meta_path)
            .map_err(|e| fs_err(meta_path.display().to_string(), e))?;
        let meta: CheckpointMetadata = serde_json::from_str(&raw).map_err(|e| {
            IoPluginError::CheckpointCorrupt {
                snapshot_id: snapshot_id.0,
                reason: format!("invalid metadata.json: {e}"),
            }
        })?;
        if meta.snapshot_id != snapshot_id {
            return Err(IoPluginError::CheckpointCorrupt {
                snapshot_id: snapshot_id.0,
                reason: format!(
                    "directory snapshot id {} does not match manifest snapshot_id {}",
                    snapshot_id.0, meta.snapshot_id.0
                ),
            }
            .into());
        }
        Ok(meta)
    }

    /// Reloads a complete `CheckpointBundle`, verifying byte lengths and FNV-1a checksums.
    pub fn load(&self, snapshot_id: SnapshotId) -> KernelResult<CheckpointBundle> {
        let meta = self.load_metadata(snapshot_id)?;
        let snap_dir = self.snapshot_dir(snapshot_id);
        let mut buffers = Vec::with_capacity(meta.buffers.len());

        for entry in &meta.buffers {
            let bin_path = snap_dir.join(&entry.file_name);
            let bytes = fs::read(&bin_path).map_err(|e| {
                IoPluginError::CheckpointCorrupt {
                    snapshot_id: snapshot_id.0,
                    reason: format!("missing or unreadable buffer file '{}': {e}", entry.file_name),
                }
            })?;
            if bytes.len() != entry.byte_len {
                return Err(IoPluginError::CheckpointCorrupt {
                    snapshot_id: snapshot_id.0,
                    reason: format!(
                        "buffer '{}' byte length {} != expected {}",
                        entry.field_meta.name,
                        bytes.len(),
                        entry.byte_len
                    ),
                }
                .into());
            }
            let actual_checksum = fnv1a_64(&bytes);
            if actual_checksum != entry.checksum_fnv64 {
                return Err(IoPluginError::CheckpointCorrupt {
                    snapshot_id: snapshot_id.0,
                    reason: format!(
                        "checksum mismatch for buffer '{}': expected {:#018x}, got {:#018x}",
                        entry.field_meta.name, entry.checksum_fnv64, actual_checksum
                    ),
                }
                .into());
            }
            let buf = deserialize_field_buffer_bytes(&entry.field_meta, &bytes, snapshot_id)?;
            buffers.push(buf);
        }

        Ok(CheckpointBundle {
            metadata: meta,
            buffers,
        })
    }

    /// Lists all persisted snapshot IDs sorted ascending.
    pub fn list(&self) -> KernelResult<Vec<SnapshotId>> {
        let mut ids = Vec::new();
        for entry_res in
            fs::read_dir(&self.root_dir).map_err(|e| fs_err(self.root_dir.display().to_string(), e))?
        {
            let entry =
                entry_res.map_err(|e| fs_err(self.root_dir.display().to_string(), e))?;
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                if let Some(rest) = name.strip_prefix("snap_") {
                    if let Ok(id) = rest.parse::<u64>() {
                        if path.join("metadata.json").is_file() {
                            ids.push(SnapshotId(id));
                        }
                    }
                }
            }
        }
        ids.sort();
        Ok(ids)
    }

    /// Deletes a persisted snapshot directory.
    pub fn delete(&self, snapshot_id: SnapshotId) -> KernelResult<()> {
        let snap_dir = self.snapshot_dir(snapshot_id);
        if !snap_dir.exists() {
            return Err(IoPluginError::CheckpointNotFound {
                snapshot_id: snapshot_id.0,
            }
            .into());
        }
        fs::remove_dir_all(&snap_dir).map_err(|e| fs_err(snap_dir.display().to_string(), e))?;
        Ok(())
    }
}

fn serialize_field_buffer_bytes(buf: &FieldBuffer) -> KernelResult<Vec<u8>> {
    match buf.meta().dtype {
        DType::F64 => {
            let slice = buf.as_f64_slice()?;
            let mut bytes = Vec::with_capacity(slice.len() * 8);
            for &v in slice {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Ok(bytes)
        }
        DType::Usize => {
            let slice = buf.as_usize_slice()?;
            let mut bytes = Vec::with_capacity(slice.len() * 8);
            for &v in slice {
                let v_u64 = u64::try_from(v).map_err(|_| {
                    DiagnosticError::new(
                        ErrorDomain::DATA_PLANE,
                        ErrorCode::INDEX_OVERFLOW,
                        format!("usize value {v} overflows u64 in checkpoint serialization"),
                    )
                })?;
                bytes.extend_from_slice(&v_u64.to_le_bytes());
            }
            Ok(bytes)
        }
    }
}

fn deserialize_field_buffer_bytes(
    meta: &FieldMeta,
    bytes: &[u8],
    snapshot_id: SnapshotId,
) -> KernelResult<FieldBuffer> {
    if bytes.len() % 8 != 0 {
        return Err(IoPluginError::CheckpointCorrupt {
            snapshot_id: snapshot_id.0,
            reason: format!(
                "buffer '{}' byte length {} is not a multiple of 8",
                meta.name,
                bytes.len()
            ),
        }
        .into());
    }
    match meta.dtype {
        DType::F64 => {
            let mut data = Vec::with_capacity(bytes.len() / 8);
            for chunk in bytes.chunks_exact(8) {
                data.push(f64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]));
            }
            FieldBuffer::new_f64(
                meta.name.clone(),
                meta.shape.clone(),
                meta.location.clone(),
                meta.units.clone(),
                data,
            )
        }
        DType::Usize => {
            let mut data = Vec::with_capacity(bytes.len() / 8);
            for chunk in bytes.chunks_exact(8) {
                let raw = u64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                let val = usize::try_from(raw).map_err(|_| {
                    DiagnosticError::new(
                        ErrorDomain::DATA_PLANE,
                        ErrorCode::INDEX_OVERFLOW,
                        format!("Checkpoint u64 value {raw} overflows usize on this platform"),
                    )
                })?;
                data.push(val);
            }
            FieldBuffer::new_usize(
                meta.name.clone(),
                meta.shape.clone(),
                meta.location.clone(),
                meta.units.clone(),
                data,
            )
        }
    }
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf29ce484222325;
    const PRIME: u64 = 0x100000001b3;
    let mut hash = OFFSET_BASIS;
    for &b in bytes {
        hash ^= u64::from(b);
        hash = hash.wrapping_mul(PRIME);
    }
    hash
}
