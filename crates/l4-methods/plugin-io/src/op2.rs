//! Optional MSC NASTRAN binary `.op2` result exporter & reader plugin (`io.export_op2`).
//!
//! Writes standard 32-bit little-endian Fortran unformatted sequential records
//! (`[rec_len_bytes: i32][payload][rec_len_bytes: i32]`) compatible with downstream NASTRAN
//! OP2 readers (pyNastran / Patran / Femap conventions):
//! - OP2 Tape Header (`NASTRAN FORT TAPE ID CODE`)
//! - `OUGV1`: Nodal 6-DOF displacement table (`[grid_id*10 + device, type=1, T1, T2, T3, R1, R2, R3]`)
//! - `OQG1`:  Nodal 6-DOF SPC reaction force table
//! - `LAMA`:  Real eigenvalue table (`[mode, order, eigenvalue, omega, freq_hz, gen_mass, gen_stiff]`)
//!
//! Also provides [`read_op2_tables`] for lossless binary verification and round-trip testing.

use std::fs;
use std::path::Path;

use fem_ir::{DofKind, DofLayout, MeshIR};
use kernel::telemetry::KernelResult;

use crate::error::{fs_err, invalid_field_err};

/// Canonical plugin identifier for the NASTRAN binary `.op2` exporter.
pub const IO_EXPORT_OP2_ID: &str = "io.export_op2";

/// One nodal 6-DOF vector row in an OP2 `OUGV1` or `OQG1` table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Op2NodalRow {
    pub external_grid_id: i32,
    pub grid_type: i32,
    pub values: [f32; 6],
}

/// One real eigenvalue row in an OP2 `LAMA` table.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Op2EigenRow {
    pub mode_number: i32,
    pub extraction_order: i32,
    pub eigenvalue: f32,
    pub radians: f32,
    pub cycles_hz: f32,
    pub generalized_mass: f32,
    pub generalized_stiffness: f32,
}

/// Parsed OP2 table returned by [`read_op2_tables`].
#[derive(Debug, Clone, PartialEq)]
pub enum Op2Table {
    Ougv1 {
        subcase_id: i32,
        rows: Vec<Op2NodalRow>,
    },
    Oqg1 {
        subcase_id: i32,
        rows: Vec<Op2NodalRow>,
    },
    Lama {
        subcase_id: i32,
        rows: Vec<Op2EigenRow>,
    },
}

/// Builder that serializes one or more NASTRAN tables into a binary `.op2` buffer.
#[derive(Debug, Clone)]
pub struct Op2Writer {
    buf: Vec<u8>,
}

impl Default for Op2Writer {
    fn default() -> Self {
        Self::new("RUSTULATION")
    }
}

impl Op2Writer {
    /// Initializes an OP2 stream with the standard NASTRAN Fortran tape header block.
    pub fn new(label: &str) -> Self {
        let mut w = Self {
            buf: Vec::with_capacity(4096),
        };
        // Record 1: key = 3 (header length in 32-bit words)
        w.write_i32_record(&[3]);
        // Record 2: Date (month, day, year)
        w.write_i32_record(&[12, 31, 26]);
        // Record 3: key = 7 (28-byte ASCII tape ID)
        w.write_i32_record(&[7]);
        w.write_bytes_record(b"NASTRAN FORT TAPE ID CODE - ");
        // Record 4: key = 2 (8-byte producer tag)
        w.write_i32_record(&[2]);
        let mut tag = [b' '; 8];
        for (i, b) in label.bytes().take(8).enumerate() {
            tag[i] = b;
        }
        w.write_bytes_record(&tag);
        // End-of-header marker (-1, 0)
        w.write_i32_record(&[-1]);
        w.write_i32_record(&[0]);
        w
    }

    /// Appends a nodal 6-DOF table (`OUGV1` displacements or `OQG1` SPC reactions) from a `MeshIR`
    /// and physical-space DOF vector sorted by ascending external grid ID.
    pub fn write_nodal_table(
        &mut self,
        table_name: &str,
        mesh: &MeshIR,
        layout: &DofLayout,
        vec: &[f64],
        subcase_id: i32,
        table_code: i32,
    ) -> KernelResult<()> {
        if vec.len() != layout.num_dofs() {
            return Err(invalid_field_err(format!(
                "OP2 {table_name}: vector length {} != num_dofs {}",
                vec.len(),
                layout.num_dofs()
            )));
        }

        let mut grid_rows: Vec<(i32, usize)> = (0..mesh.num_nodes())
            .map(|i| {
                let ext = mesh
                    .external_ids
                    .external_node_id(fem_ir::NodeId(i))
                    .unwrap_or((i + 1) as i64) as i32;
                (ext, i)
            })
            .collect();
        grid_rows.sort_by_key(|&(ext, _)| ext);

        self.write_table_header(table_name, subcase_id, table_code, 8);

        let mut payload = Vec::with_capacity(grid_rows.len() * 8 * 4);
        const DOFS: [DofKind; 6] = [
            DofKind::Tx,
            DofKind::Ty,
            DofKind::Tz,
            DofKind::Rx,
            DofKind::Ry,
            DofKind::Rz,
        ];
        for (ext_id, idx) in grid_rows {
            let nid = fem_ir::NodeId(idx);
            let device_code = ext_id.saturating_mul(10).saturating_add(1);
            payload.extend_from_slice(&device_code.to_le_bytes());
            payload.extend_from_slice(&1_i32.to_le_bytes()); // grid type 1 = G
            for dk in DOFS {
                let val = layout.node_dof(nid, dk).map(|d| vec[d]).unwrap_or(0.0) as f32;
                payload.extend_from_slice(&val.to_le_bytes());
            }
        }
        let nwords = (payload.len() / 4) as i32;
        self.write_i32_record(&[nwords]);
        self.write_bytes_record(&payload);
        self.write_table_trailer();
        Ok(())
    }

    /// Appends an `OUGV1` nodal displacement table (`table_code = 1`).
    pub fn write_ougv1_displacements(
        &mut self,
        mesh: &MeshIR,
        layout: &DofLayout,
        u: &[f64],
        subcase_id: i32,
    ) -> KernelResult<()> {
        self.write_nodal_table("OUGV1", mesh, layout, u, subcase_id, 1)
    }

    /// Appends an `OQG1` nodal SPC reaction force table (`table_code = 3`).
    pub fn write_oqg1_spc_forces(
        &mut self,
        mesh: &MeshIR,
        layout: &DofLayout,
        reactions: &[f64],
        subcase_id: i32,
    ) -> KernelResult<()> {
        self.write_nodal_table("OQG1", mesh, layout, reactions, subcase_id, 3)
    }

    /// Appends a `LAMA` real eigenvalue table (`table_code = 7`, 7 words per mode).
    pub fn write_lama_eigenvalues(
        &mut self,
        eigenvalues: &[f64],
        subcase_id: i32,
    ) -> KernelResult<()> {
        self.write_table_header("LAMA", subcase_id, 7, 7);
        let mut payload = Vec::with_capacity(eigenvalues.len() * 7 * 4);
        for (i, &lam) in eigenvalues.iter().enumerate() {
            let mode = (i + 1) as i32;
            let omega = lam.max(0.0).sqrt();
            let hz = omega / (2.0 * std::f64::consts::PI);
            let gm = 1.0_f32;
            let gs = lam as f32;
            payload.extend_from_slice(&mode.to_le_bytes());
            payload.extend_from_slice(&mode.to_le_bytes());
            payload.extend_from_slice(&(lam as f32).to_le_bytes());
            payload.extend_from_slice(&(omega as f32).to_le_bytes());
            payload.extend_from_slice(&(hz as f32).to_le_bytes());
            payload.extend_from_slice(&gm.to_le_bytes());
            payload.extend_from_slice(&gs.to_le_bytes());
        }
        let nwords = (payload.len() / 4) as i32;
        self.write_i32_record(&[nwords]);
        self.write_bytes_record(&payload);
        self.write_table_trailer();
        Ok(())
    }

    /// Finalizes the OP2 byte stream with an EOF marker (`0`) and returns raw bytes.
    pub fn finish(mut self) -> Vec<u8> {
        self.write_i32_record(&[0]);
        self.buf
    }

    /// Finalizes and writes the binary `.op2` file to `path`.
    pub fn write_file(self, path: impl AsRef<Path>) -> KernelResult<()> {
        let p = path.as_ref();
        if let Some(parent) = p.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)
                    .map_err(|e| fs_err(parent.display().to_string(), e))?;
            }
        }
        let bytes = self.finish();
        fs::write(p, bytes).map_err(|e| fs_err(p.display().to_string(), e))
    }

    fn write_table_header(&mut self, name: &str, subcase_id: i32, table_code: i32, num_wide: i32) {
        // Table name record (2 words = 8 ASCII bytes padded with spaces)
        self.write_i32_record(&[2]);
        let mut nbuf = [b' '; 8];
        for (i, b) in name.bytes().take(8).enumerate() {
            nbuf[i] = b;
        }
        self.write_bytes_record(&nbuf);
        // Subtable header marker (-1, 0, -2, 0) + 146-word MSC OP2 table-3 header
        self.write_i32_record(&[-1]);
        self.write_i32_record(&[0]);
        let mut hdr = [0_i32; 146];
        hdr[0] = 1; // analysis_code (1 = statics / 2 = modes)
        hdr[1] = table_code;
        hdr[3] = subcase_id;
        hdr[9] = num_wide;
        self.write_i32_record(&[146]);
        self.write_i32_record(&hdr);
        self.write_i32_record(&[-3]);
        self.write_i32_record(&[0]);
    }

    fn write_table_trailer(&mut self) {
        self.write_i32_record(&[-4]);
        self.write_i32_record(&[0]);
    }

    fn write_i32_record(&mut self, words: &[i32]) {
        let len_bytes = (words.len() * 4) as i32;
        self.buf.extend_from_slice(&len_bytes.to_le_bytes());
        for &w in words {
            self.buf.extend_from_slice(&w.to_le_bytes());
        }
        self.buf.extend_from_slice(&len_bytes.to_le_bytes());
    }

    fn write_bytes_record(&mut self, bytes: &[u8]) {
        let len_bytes = bytes.len() as i32;
        self.buf.extend_from_slice(&len_bytes.to_le_bytes());
        self.buf.extend_from_slice(bytes);
        self.buf.extend_from_slice(&len_bytes.to_le_bytes());
    }
}

/// Parses Fortran unformatted sequential records from a binary `.op2` byte slice and extracts
/// all `OUGV1`, `OQG1`, and `LAMA` tables written by [`Op2Writer`].
pub fn read_op2_tables(bytes: &[u8]) -> KernelResult<Vec<Op2Table>> {
    let mut records: Vec<&[u8]> = Vec::new();
    let mut pos = 0usize;
    while pos + 4 <= bytes.len() {
        let len = i32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        if len < 0 {
            return Err(invalid_field_err(format!(
                "Negative Fortran record length {len} at byte offset {pos}"
            )));
        }
        let ulen = len as usize;
        pos += 4;
        if pos + ulen + 4 > bytes.len() {
            return Err(invalid_field_err(format!(
                "Truncated Fortran record of {ulen} bytes at offset {pos}"
            )));
        }
        let payload = &bytes[pos..pos + ulen];
        pos += ulen;
        let trail = i32::from_le_bytes(bytes[pos..pos + 4].try_into().unwrap());
        pos += 4;
        if trail != len {
            return Err(invalid_field_err(format!(
                "Fortran record marker mismatch: leading={len}, trailing={trail}"
            )));
        }
        records.push(payload);
    }

    let read_i32 = |b: &[u8], off: usize| -> i32 {
        i32::from_le_bytes(b[off..off + 4].try_into().unwrap())
    };
    let read_f32 = |b: &[u8], off: usize| -> f32 {
        f32::from_le_bytes(b[off..off + 4].try_into().unwrap())
    };

    let mut tables = Vec::new();
    let mut i = 0usize;
    while i + 9 < records.len() {
        // Match 8-byte ASCII table name preceded by word-count [2]
        if records[i].len() == 4 && read_i32(records[i], 0) == 2 && records[i + 1].len() == 8 {
            let name = std::str::from_utf8(records[i + 1]).unwrap_or("").trim();
            if matches!(name, "OUGV1" | "OQG1" | "LAMA") {
                // Header record is at i + 5 (146 words = 584 bytes), payload is at i + 9
                let hdr = records[i + 5];
                if hdr.len() != 146 * 4 {
                    return Err(invalid_field_err(format!(
                        "OP2 {name} header length {} != 584 bytes",
                        hdr.len()
                    )));
                }
                let subcase_id = read_i32(hdr, 3 * 4);
                let payload = records[i + 9];
                match name {
                    "OUGV1" | "OQG1" => {
                        let nrows = payload.len() / (8 * 4);
                        let mut rows = Vec::with_capacity(nrows);
                        for r in 0..nrows {
                            let base = r * 32;
                            let dev = read_i32(payload, base);
                            let gtype = read_i32(payload, base + 4);
                            let mut vals = [0.0_f32; 6];
                            for k in 0..6 {
                                vals[k] = read_f32(payload, base + (2 + k) * 4);
                            }
                            rows.push(Op2NodalRow {
                                external_grid_id: (dev - 1) / 10,
                                grid_type: gtype,
                                values: vals,
                            });
                        }
                        if name == "OUGV1" {
                            tables.push(Op2Table::Ougv1 { subcase_id, rows });
                        } else {
                            tables.push(Op2Table::Oqg1 { subcase_id, rows });
                        }
                    }
                    "LAMA" => {
                        let nrows = payload.len() / (7 * 4);
                        let mut rows = Vec::with_capacity(nrows);
                        for r in 0..nrows {
                            let base = r * 28;
                            rows.push(Op2EigenRow {
                                mode_number: read_i32(payload, base),
                                extraction_order: read_i32(payload, base + 4),
                                eigenvalue: read_f32(payload, base + 8),
                                radians: read_f32(payload, base + 12),
                                cycles_hz: read_f32(payload, base + 16),
                                generalized_mass: read_f32(payload, base + 20),
                                generalized_stiffness: read_f32(payload, base + 24),
                            });
                        }
                        tables.push(Op2Table::Lama { subcase_id, rows });
                    }
                    _ => {}
                }
                i += 11;
                continue;
            }
        }
        i += 1;
    }

    Ok(tables)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fem_ir::{CellType, DofLayoutBuilder, ElementBlock, ExternalIdMap, NodeId, PropertyId};
    use std::collections::BTreeMap;

    #[test]
    fn op2_binary_fortran_records_roundtrip_ougv1_oqg1_and_lama() {
        let mut ext = ExternalIdMap::default();
        ext.node_int_to_ext = vec![101, 202];
        ext.node_ext_to_int.insert(101, NodeId(0));
        ext.node_ext_to_int.insert(202, NodeId(1));
        let mesh = MeshIR {
            coords: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            blocks: vec![ElementBlock::new(CellType::Line2, PropertyId(1))],
            groups: Vec::new(),
            frames: BTreeMap::new(),
            node_frames: BTreeMap::new(),
            external_ids: ext,
            units_tag: None,
        };
        let mut lb = DofLayoutBuilder::new();
        for n in [NodeId(0), NodeId(1)] {
            lb.activate_node_dofs(
                n,
                &[
                    DofKind::Tx,
                    DofKind::Ty,
                    DofKind::Tz,
                    DofKind::Rx,
                    DofKind::Ry,
                    DofKind::Rz,
                ],
            );
        }
        let layout = lb.build_serial();
        let u = vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.25e-3, -2.5e-3, 3.75e-3, 0.01, -0.02, 0.03,
        ];
        let r = vec![
            -100.0, 200.0, -300.0, 10.0, -20.0, 30.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        ];
        let eigs = vec![39.4784176, 157.91367, 355.30576];

        let mut writer = Op2Writer::default();
        writer.write_ougv1_displacements(&mesh, &layout, &u, 1).unwrap();
        writer.write_oqg1_spc_forces(&mesh, &layout, &r, 1).unwrap();
        writer.write_lama_eigenvalues(&eigs, 2).unwrap();
        let bytes = writer.finish();

        let parsed = read_op2_tables(&bytes).unwrap();
        assert_eq!(parsed.len(), 3);
        match &parsed[0] {
            Op2Table::Ougv1 { subcase_id, rows } => {
                assert_eq!(*subcase_id, 1);
                assert_eq!(rows.len(), 2);
                assert_eq!(rows[0].external_grid_id, 101);
                assert_eq!(rows[1].external_grid_id, 202);
                assert!((rows[1].values[0] - 1.25e-3).abs() < 1e-8);
                assert!((rows[1].values[5] - 0.03).abs() < 1e-7);
            }
            other => panic!("Expected Ougv1, got {other:?}"),
        }
        match &parsed[1] {
            Op2Table::Oqg1 { subcase_id, rows } => {
                assert_eq!(*subcase_id, 1);
                assert!((rows[0].values[0] + 100.0).abs() < 1e-5);
                assert!((rows[0].values[2] + 300.0).abs() < 1e-5);
            }
            other => panic!("Expected Oqg1, got {other:?}"),
        }
        match &parsed[2] {
            Op2Table::Lama { subcase_id, rows } => {
                assert_eq!(*subcase_id, 2);
                assert_eq!(rows.len(), 3);
                assert!((rows[0].cycles_hz - 1.0).abs() < 1e-5);
                assert!((rows[1].cycles_hz - 2.0).abs() < 1e-5);
                assert!((rows[2].cycles_hz - 3.0).abs() < 1e-5);
            }
            other => panic!("Expected Lama, got {other:?}"),
        }
    }
}
