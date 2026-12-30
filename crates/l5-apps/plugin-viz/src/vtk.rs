//! Standard ParaView-ready VTK XML `.vtu` (UnstructuredGrid) and `.vtp` (PolyData) writers.

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::scene::{VizMesh, VizParticles, VizScene, VizVectors};
use crate::VizPluginError;

const VTK_LINE: u8 = 3;
const VTK_TRIANGLE: u8 = 5;

fn xml_escape_attr(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(ch),
        }
    }
    out
}

fn ensure_parent_dir(path: &Path) -> Result<(), VizPluginError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    Ok(())
}

/// Serializes a `VizMesh` at `frame_idx` to a standard ParaView-compatible VTK XML `.vtu` string.
pub fn mesh_to_vtu_xml(mesh: &VizMesh, frame_idx: usize) -> Result<String, VizPluginError> {
    mesh.validate()?;

    let num_points = mesh.vertices.len();
    let use_triangles = !mesh.triangles.is_empty();
    let num_cells = if use_triangles {
        mesh.triangles.len()
    } else {
        mesh.edges.len()
    };

    // Check frame_idx against multi-frame arrays when non-empty.
    for sf in &mesh.scalar_fields {
        if !sf.frames.is_empty() && frame_idx >= sf.frames.len() && sf.frames.len() > 1 {
            return Err(VizPluginError::FrameOutOfRange {
                frame: frame_idx,
                available: sf.frames.len(),
            });
        }
    }
    if !mesh.disp_frames.is_empty()
        && frame_idx >= mesh.disp_frames.len()
        && mesh.disp_frames.len() > 1
    {
        return Err(VizPluginError::FrameOutOfRange {
            frame: frame_idx,
            available: mesh.disp_frames.len(),
        });
    }

    let mut xml = String::with_capacity(1024 + num_points * 32 + num_cells * 16);
    xml.push_str("<?xml version=\"1.0\"?>\n");
    xml.push_str("<VTKFile type=\"UnstructuredGrid\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
    xml.push_str("  <UnstructuredGrid>\n");
    let _ = writeln!(
        xml,
        "    <Piece NumberOfPoints=\"{num_points}\" NumberOfCells=\"{num_cells}\">"
    );

    // PointData: scalar fields + displacement vector (if present)
    let first_scalar = mesh
        .scalar_fields
        .first()
        .map(|s| xml_escape_attr(&s.name));
    let has_disp = !mesh.disp_frames.is_empty();

    xml.push_str("      <PointData");
    if let Some(ref sname) = first_scalar {
        let _ = write!(xml, " Scalars=\"{sname}\"");
    }
    if has_disp {
        xml.push_str(" Vectors=\"displacement\"");
    }
    xml.push_str(">\n");

    for sf in &mesh.scalar_fields {
        if sf.frames.is_empty() {
            continue;
        }
        let values = if sf.frames.len() == 1 {
            &sf.frames[0]
        } else {
            &sf.frames[frame_idx]
        };
        let esc_name = xml_escape_attr(&sf.name);
        let _ = writeln!(
            xml,
            "        <DataArray type=\"Float32\" Name=\"{esc_name}\" format=\"ascii\">"
        );
        xml.push_str("          ");
        for (i, &val) in values.iter().enumerate() {
            if i > 0 {
                xml.push(' ');
            }
            let _ = write!(xml, "{val:.6e}");
        }
        xml.push_str("\n        </DataArray>\n");
    }

    if has_disp {
        let disp = if mesh.disp_frames.len() == 1 {
            &mesh.disp_frames[0]
        } else {
            &mesh.disp_frames[frame_idx]
        };
        xml.push_str(
            "        <DataArray type=\"Float32\" Name=\"displacement\" NumberOfComponents=\"3\" format=\"ascii\">\n",
        );
        xml.push_str("          ");
        for (i, d) in disp.iter().enumerate() {
            if i > 0 {
                xml.push(' ');
            }
            let _ = write!(xml, "{:.6e} {:.6e} {:.6e}", d[0], d[1], d[2]);
        }
        xml.push_str("\n        </DataArray>\n");
    }
    xml.push_str("      </PointData>\n");

    // Points
    xml.push_str("      <Points>\n");
    xml.push_str(
        "        <DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">\n",
    );
    xml.push_str("          ");
    for (i, v) in mesh.vertices.iter().enumerate() {
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{:.6e} {:.6e} {:.6e}", v[0], v[1], v[2]);
    }
    xml.push_str("\n        </DataArray>\n");
    xml.push_str("      </Points>\n");

    // Cells
    xml.push_str("      <Cells>\n");
    xml.push_str("        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n");
    xml.push_str("          ");
    if use_triangles {
        for (i, t) in mesh.triangles.iter().enumerate() {
            if i > 0 {
                xml.push(' ');
            }
            let _ = write!(xml, "{} {} {}", t[0], t[1], t[2]);
        }
    } else {
        for (i, e) in mesh.edges.iter().enumerate() {
            if i > 0 {
                xml.push(' ');
            }
            let _ = write!(xml, "{} {}", e[0], e[1]);
        }
    }
    xml.push_str("\n        </DataArray>\n");

    xml.push_str("        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n");
    xml.push_str("          ");
    let stride = if use_triangles { 3 } else { 2 };
    for i in 0..num_cells {
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{}", (i + 1) * stride);
    }
    xml.push_str("\n        </DataArray>\n");

    xml.push_str("        <DataArray type=\"UInt8\" Name=\"types\" format=\"ascii\">\n");
    xml.push_str("          ");
    let cell_type = if use_triangles { VTK_TRIANGLE } else { VTK_LINE };
    for i in 0..num_cells {
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{cell_type}");
    }
    xml.push_str("\n        </DataArray>\n");
    xml.push_str("      </Cells>\n");

    xml.push_str("    </Piece>\n");
    xml.push_str("  </UnstructuredGrid>\n");
    xml.push_str("</VTKFile>\n");
    Ok(xml)
}

/// Writes a `VizMesh` frame as a standard ParaView `.vtu` file.
pub fn write_vtu(
    mesh: &VizMesh,
    frame_idx: usize,
    path: impl AsRef<Path>,
) -> Result<(), VizPluginError> {
    let xml = mesh_to_vtu_xml(mesh, frame_idx)?;
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    fs::write(path, xml)?;
    Ok(())
}

/// Serializes the mesh inside a `VizScene` at `frame_idx` to a VTK XML `.vtu` string.
pub fn scene_to_vtu_xml(scene: &VizScene, frame_idx: usize) -> Result<String, VizPluginError> {
    let mesh = scene.mesh.as_ref().ok_or_else(|| {
        VizPluginError::InvalidScene(format!(
            "scene '{}' has no mesh to export as .vtu",
            scene.id
        ))
    })?;
    mesh_to_vtu_xml(mesh, frame_idx)
}

/// Writes a `VizScene`'s mesh frame as a standard ParaView `.vtu` file.
pub fn write_scene_vtu(
    scene: &VizScene,
    frame_idx: usize,
    path: impl AsRef<Path>,
) -> Result<(), VizPluginError> {
    let xml = scene_to_vtu_xml(scene, frame_idx)?;
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    fs::write(path, xml)?;
    Ok(())
}

/// Serializes a `VizParticles` frame to a standard ParaView-compatible VTK XML `.vtp` (PolyData) string.
pub fn particles_to_vtp_xml(
    particles: &VizParticles,
    frame_idx: usize,
) -> Result<String, VizPluginError> {
    particles.validate()?;
    if frame_idx >= particles.frames.len() {
        return Err(VizPluginError::FrameOutOfRange {
            frame: frame_idx,
            available: particles.frames.len(),
        });
    }
    let frame = &particles.frames[frame_idx];
    let n = frame.positions.len();
    let scalar_name = if particles.scalar_name.is_empty() {
        "scalar"
    } else {
        particles.scalar_name.as_str()
    };
    let esc_name = xml_escape_attr(scalar_name);

    let mut xml = String::with_capacity(1024 + n * 40);
    xml.push_str("<?xml version=\"1.0\"?>\n");
    xml.push_str("<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
    xml.push_str("  <PolyData>\n");
    let _ = writeln!(
        xml,
        "    <Piece NumberOfPoints=\"{n}\" NumberOfVerts=\"{n}\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">"
    );

    if !frame.scalars.is_empty() {
        let _ = writeln!(xml, "      <PointData Scalars=\"{esc_name}\">");
        let _ = writeln!(
            xml,
            "        <DataArray type=\"Float32\" Name=\"{esc_name}\" format=\"ascii\">"
        );
        xml.push_str("          ");
        for (i, &s) in frame.scalars.iter().enumerate() {
            if i > 0 {
                xml.push(' ');
            }
            let _ = write!(xml, "{s:.6e}");
        }
        xml.push_str("\n        </DataArray>\n");
        xml.push_str("      </PointData>\n");
    } else {
        xml.push_str("      <PointData/>\n");
    }

    xml.push_str("      <Points>\n");
    xml.push_str(
        "        <DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">\n",
    );
    xml.push_str("          ");
    for (i, p) in frame.positions.iter().enumerate() {
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{:.6e} {:.6e} {:.6e}", p[0], p[1], p[2]);
    }
    xml.push_str("\n        </DataArray>\n");
    xml.push_str("      </Points>\n");

    xml.push_str("      <Verts>\n");
    xml.push_str("        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n");
    xml.push_str("          ");
    for i in 0..n {
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{i}");
    }
    xml.push_str("\n        </DataArray>\n");
    xml.push_str("        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n");
    xml.push_str("          ");
    for i in 0..n {
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{}", i + 1);
    }
    xml.push_str("\n        </DataArray>\n");
    xml.push_str("      </Verts>\n");

    xml.push_str("    </Piece>\n");
    xml.push_str("  </PolyData>\n");
    xml.push_str("</VTKFile>\n");
    Ok(xml)
}

/// Writes a `VizParticles` frame as a standard ParaView `.vtp` (PolyData) file.
pub fn write_vtp(
    particles: &VizParticles,
    frame_idx: usize,
    path: impl AsRef<Path>,
) -> Result<(), VizPluginError> {
    let xml = particles_to_vtp_xml(particles, frame_idx)?;
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    fs::write(path, xml)?;
    Ok(())
}

/// Serializes a `VizVectors` arrow cloud as a ParaView-ready VTK XML `.vtp` PolyData string
/// containing both `magnitude` scalar and 3-component vector array for Glyph filtering.
pub fn vectors_to_vtp_xml(vectors: &VizVectors) -> Result<String, VizPluginError> {
    vectors.validate()?;
    let n = vectors.origins.len();
    let vec_name = if vectors.name.is_empty() {
        "velocity"
    } else {
        vectors.name.as_str()
    };
    let esc_name = xml_escape_attr(vec_name);

    let mut xml = String::with_capacity(1024 + n * 64);
    xml.push_str("<?xml version=\"1.0\"?>\n");
    xml.push_str("<VTKFile type=\"PolyData\" version=\"0.1\" byte_order=\"LittleEndian\">\n");
    xml.push_str("  <PolyData>\n");
    let _ = writeln!(
        xml,
        "    <Piece NumberOfPoints=\"{n}\" NumberOfVerts=\"{n}\" NumberOfLines=\"0\" NumberOfStrips=\"0\" NumberOfPolys=\"0\">"
    );
    let _ = writeln!(
        xml,
        "      <PointData Scalars=\"magnitude\" Vectors=\"{esc_name}\">"
    );
    xml.push_str("        <DataArray type=\"Float32\" Name=\"magnitude\" format=\"ascii\">\n");
    xml.push_str("          ");
    for (i, &m) in vectors.magnitudes.iter().enumerate() {
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{m:.6e}");
    }
    xml.push_str("\n        </DataArray>\n");

    let _ = writeln!(
        xml,
        "        <DataArray type=\"Float32\" Name=\"{esc_name}\" NumberOfComponents=\"3\" format=\"ascii\">"
    );
    xml.push_str("          ");
    for i in 0..n {
        if i > 0 {
            xml.push(' ');
        }
        let m = vectors.magnitudes[i];
        let d = vectors.dirs[i];
        let _ = write!(xml, "{:.6e} {:.6e} {:.6e}", d[0] * m, d[1] * m, d[2] * m);
    }
    xml.push_str("\n        </DataArray>\n");
    xml.push_str("      </PointData>\n");

    xml.push_str("      <Points>\n");
    xml.push_str(
        "        <DataArray type=\"Float32\" NumberOfComponents=\"3\" format=\"ascii\">\n",
    );
    xml.push_str("          ");
    for (i, o) in vectors.origins.iter().enumerate() {
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{:.6e} {:.6e} {:.6e}", o[0], o[1], o[2]);
    }
    xml.push_str("\n        </DataArray>\n");
    xml.push_str("      </Points>\n");

    xml.push_str("      <Verts>\n");
    xml.push_str("        <DataArray type=\"Int32\" Name=\"connectivity\" format=\"ascii\">\n");
    xml.push_str("          ");
    for i in 0..n {
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{i}");
    }
    xml.push_str("\n        </DataArray>\n");
    xml.push_str("        <DataArray type=\"Int32\" Name=\"offsets\" format=\"ascii\">\n");
    xml.push_str("          ");
    for i in 0..n {
        if i > 0 {
            xml.push(' ');
        }
        let _ = write!(xml, "{}", i + 1);
    }
    xml.push_str("\n        </DataArray>\n");
    xml.push_str("      </Verts>\n");

    xml.push_str("    </Piece>\n");
    xml.push_str("  </PolyData>\n");
    xml.push_str("</VTKFile>\n");
    Ok(xml)
}

/// Writes a `VizVectors` arrow cloud as a ParaView `.vtp` file.
pub fn write_vectors_vtp(
    vectors: &VizVectors,
    path: impl AsRef<Path>,
) -> Result<(), VizPluginError> {
    let xml = vectors_to_vtp_xml(vectors)?;
    let path = path.as_ref();
    ensure_parent_dir(path)?;
    fs::write(path, xml)?;
    Ok(())
}
