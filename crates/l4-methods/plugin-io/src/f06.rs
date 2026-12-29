//! Optional NASTRAN-style `.f06` text exporter plugin (`io.export_f06`).
//!
//! Formats standard NASTRAN-compatible ASCII tables:
//! - `D I S P L A C E M E N T   V E C T O R` (`export_f06_displacements`)
//! - `R E A L   E I G E N V A L U E S` (`export_f06_eigenvalues`)
//! - `F O R C E S   O F   S I N G L E - P O I N T   C O N S T R A I N T` (`export_f06_spc_forces`)
//!
//! Uses `ExternalIdMap` so grid IDs match the original NASTRAN `.bdf` numbering in sorted order.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use fem_ir::{DofKind, DofLayout, MeshIR, NodeId};
use kernel::telemetry::KernelResult;

use crate::error::{fs_err, invalid_field_err};

/// Canonical plugin identifier for the NASTRAN `.f06` text exporter.
pub const IO_EXPORT_F06_ID: &str = "io.export_f06";

/// Formatting options for NASTRAN `.f06` tabular output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct F06Config {
    pub title: String,
    pub subtitle: String,
    pub label: String,
    /// Optional scalar-point internal node indices (marked `S` instead of `G` in TYPE column).
    pub scalar_points: Vec<NodeId>,
}

impl Default for F06Config {
    fn default() -> Self {
        Self {
            title: "RUSTULATION NASTRAN-COMPATIBLE OUTPUT".to_string(),
            subtitle: String::new(),
            label: String::new(),
            scalar_points: Vec::new(),
        }
    }
}

/// Formats a full physical-space displacement vector `u` into a NASTRAN-style `.f06`
/// `D I S P L A C E M E N T   V E C T O R` table sorted by ascending external grid ID.
pub fn export_f06_displacements(
    mesh: &MeshIR,
    layout: &DofLayout,
    u: &[f64],
    subcase_id: u32,
    config: Option<&F06Config>,
) -> KernelResult<String> {
    if u.len() != layout.num_dofs() {
        return Err(invalid_field_err(format!(
            "export_f06_displacements: u length {} != layout.num_dofs() {}",
            u.len(),
            layout.num_dofs()
        )));
    }
    let default_cfg = F06Config::default();
    let cfg = config.unwrap_or(&default_cfg);
    Ok(format_nodal_6dof_table(
        mesh,
        layout,
        u,
        subcase_id,
        cfg,
        "D I S P L A C E M E N T   V E C T O R",
    ))
}

/// Formats recovered single-point constraint reaction forces into a NASTRAN-style `.f06`
/// `F O R C E S   O F   S I N G L E - P O I N T   C O N S T R A I N T` table.
pub fn export_f06_spc_forces(
    mesh: &MeshIR,
    layout: &DofLayout,
    reactions: &[f64],
    subcase_id: u32,
    config: Option<&F06Config>,
) -> KernelResult<String> {
    if reactions.len() != layout.num_dofs() {
        return Err(invalid_field_err(format!(
            "export_f06_spc_forces: reactions length {} != layout.num_dofs() {}",
            reactions.len(),
            layout.num_dofs()
        )));
    }
    let default_cfg = F06Config::default();
    let cfg = config.unwrap_or(&default_cfg);
    Ok(format_nodal_6dof_table(
        mesh,
        layout,
        reactions,
        subcase_id,
        cfg,
        "F O R C E S   O F   S I N G L E - P O I N T   C O N S T R A I N T",
    ))
}

/// Formats generalized eigenvalues `λ = ω²` (rad²/s²) into a NASTRAN-style `.f06`
/// `R E A L   E I G E N V A L U E S` summary table.
///
/// If `generalized_mass` is `None`, assumes mass-normalized modes (`M_gen = 1.0`).
pub fn export_f06_eigenvalues(
    eigenvalues_rad_sq: &[f64],
    generalized_mass: Option<&[f64]>,
    subcase_id: u32,
    config: Option<&F06Config>,
) -> KernelResult<String> {
    if let Some(gm) = generalized_mass {
        if gm.len() != eigenvalues_rad_sq.len() {
            return Err(invalid_field_err(format!(
                "export_f06_eigenvalues: generalized_mass len {} != eigenvalues len {}",
                gm.len(),
                eigenvalues_rad_sq.len()
            )));
        }
    }
    let default_cfg = F06Config::default();
    let cfg = config.unwrap_or(&default_cfg);
    let mut out = String::with_capacity(512 + eigenvalues_rad_sq.len() * 110);

    write_f06_banner(&mut out, cfg, subcase_id);
    writeln!(out, "                                              R E A L   E I G E N V A L U E S").unwrap();
    writeln!(
        out,
        "   MODE    EXTRACTION      EIGENVALUE            RADIANS             CYCLES            GENERALIZED         GENERALIZED"
    )
    .unwrap();
    writeln!(
        out,
        "    NO.       ORDER                                                                       MASS              STIFFNESS"
    )
    .unwrap();

    let two_pi = 2.0 * std::f64::consts::PI;
    for (idx, &lam) in eigenvalues_rad_sq.iter().enumerate() {
        let mode_no = idx + 1;
        let rad = lam.max(0.0).sqrt();
        let cycles = rad / two_pi;
        let gm = generalized_mass.map(|m| m[idx]).unwrap_or(1.0);
        let gk = lam * gm;
        writeln!(
            out,
            "{mode_no:>7}  {mode_no:>10}  {:>18.6E}  {:>18.6E}  {:>18.6E}  {:>18.6E}  {:>18.6E}",
            clean_zero(lam),
            clean_zero(rad),
            clean_zero(cycles),
            clean_zero(gm),
            clean_zero(gk)
        )
        .unwrap();
    }
    Ok(out)
}

/// Writes `.f06` text content to `path`, creating parent directories when needed.
pub fn write_f06_file(path: &Path, content: &str) -> KernelResult<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| fs_err(parent.display().to_string(), e))?;
        }
    }
    fs::write(path, content).map_err(|e| fs_err(path.display().to_string(), e))?;
    Ok(())
}

fn format_nodal_6dof_table(
    mesh: &MeshIR,
    layout: &DofLayout,
    values: &[f64],
    subcase_id: u32,
    cfg: &F06Config,
    header: &str,
) -> String {
    let n_nodes = mesh.num_nodes();
    let mut rows: Vec<(i64, NodeId)> = (0..n_nodes)
        .map(|i| {
            let nid = NodeId(i);
            let ext = mesh
                .external_ids
                .external_node_id(nid)
                .unwrap_or((i + 1) as i64);
            (ext, nid)
        })
        .collect();
    rows.sort_by_key(|&(ext, _)| ext);

    let mut out = String::with_capacity(512 + n_nodes * 115);
    write_f06_banner(&mut out, cfg, subcase_id);
    writeln!(out, "                                        {header}").unwrap();
    writeln!(
        out,
        "      POINT ID.   TYPE          T1             T2             T3             R1             R2             R3"
    )
    .unwrap();

    let dof_kinds = [
        DofKind::Tx,
        DofKind::Ty,
        DofKind::Tz,
        DofKind::Rx,
        DofKind::Ry,
        DofKind::Rz,
    ];
    for (ext_id, nid) in rows {
        let mut comp = [0.0_f64; 6];
        for (k, &dk) in dof_kinds.iter().enumerate() {
            if let Some(d) = layout.node_dof(nid, dk) {
                comp[k] = clean_zero(values[d]);
            }
        }
        let kind_ch = if cfg.scalar_points.contains(&nid) {
            'S'
        } else {
            'G'
        };
        writeln!(
            out,
            "{ext_id:>14}      {kind_ch}   {:>14.6E} {:>14.6E} {:>14.6E} {:>14.6E} {:>14.6E} {:>14.6E}",
            comp[0], comp[1], comp[2], comp[3], comp[4], comp[5]
        )
        .unwrap();
    }
    out
}

fn write_f06_banner(out: &mut String, cfg: &F06Config, subcase_id: u32) {
    writeln!(out, "1    {}", cfg.title).unwrap();
    if !cfg.subtitle.is_empty() {
        writeln!(out, "     {}", cfg.subtitle).unwrap();
    }
    if !cfg.label.is_empty() {
        writeln!(out, "     {}", cfg.label).unwrap();
    }
    writeln!(out, "0                                                                                                            SUBCASE {subcase_id}").unwrap();
    writeln!(out).unwrap();
}

#[inline]
fn clean_zero(v: f64) -> f64 {
    if v.abs() < 1e-300 {
        0.0
    } else {
        v
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fem_ir::builtin::generate_quad4_grid;
    use fem_ir::{DofLayoutBuilder, PropertyId};

    #[test]
    fn f06_displacements_and_eigenvalues_format_cleanly() {
        let mesh = generate_quad4_grid(1.0, 1.0, 1, 1, PropertyId(1)).unwrap();
        let mut lb = DofLayoutBuilder::new();
        for i in 0..mesh.num_nodes() {
            lb.activate_node_dofs(NodeId(i), &[DofKind::Tx, DofKind::Ty]);
        }
        let layout = lb.build_serial();
        let u: Vec<f64> = (0..layout.num_dofs()).map(|i| (i as f64 + 1.0) * 1e-3).collect();
        let text = export_f06_displacements(&mesh, &layout, &u, 1, None).unwrap();
        assert!(text.contains("D I S P L A C E M E N T   V E C T O R"));
        assert!(text.contains("SUBCASE 1"));
        assert!(text.contains("POINT ID."));
        assert!(text.contains("1.000000E-3") || text.contains("1.000000E-03") || text.contains("1.000000E"));

        let eigs = [100.0, 400.0, 900.0];
        let eig_text = export_f06_eigenvalues(&eigs, None, 1, None).unwrap();
        assert!(eig_text.contains("R E A L   E I G E N V A L U E S"));
        assert!(eig_text.contains("CYCLES"));
        assert!(eig_text.contains("GENERALIZED"));
    }
}
