//! Domain-agnostic 2D/3D + transient/modal `VizScene` schema and mesh surface extractors.

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::VizPluginError;

fn default_curve_style() -> String {
    "line".to_string()
}

fn default_curve_color() -> String {
    "#2563eb".to_string()
}

/// Top-level manifest listing all scenes served by the interactive WebGL viewer (`scenes/manifest.json`).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VizManifest {
    #[serde(default = "default_manifest_version")]
    pub version: String,
    #[serde(default)]
    pub title: String,
    pub scenes: Vec<VizManifestEntry>,
}

fn default_manifest_version() -> String {
    "1.0".to_string()
}

impl VizManifest {
    /// Creates a new manifest with the given title and scene entries.
    pub fn new(title: impl Into<String>, scenes: Vec<VizManifestEntry>) -> Self {
        Self {
            version: default_manifest_version(),
            title: title.into(),
            scenes,
        }
    }

    /// Writes the manifest as formatted JSON to `path`, creating parent directories as needed.
    pub fn write_json(&self, path: impl AsRef<Path>) -> Result<(), VizPluginError> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, json)?;
        Ok(())
    }

    /// Reads a manifest JSON file from disk.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, VizPluginError> {
        let text = fs::read_to_string(path)?;
        Ok(serde_json::from_str(&text)?)
    }
}

/// Lightweight index entry inside `manifest.json` for fast case sidebar rendering.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VizManifestEntry {
    pub id: String,
    pub title: String,
    pub category: String,
    pub dimension: u8,
    #[serde(default)]
    pub is_transient: bool,
    #[serde(default)]
    pub is_modal: bool,
    #[serde(default)]
    pub badge: String,
    pub file: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vtu_file: Option<String>,
    #[serde(default)]
    pub has_mesh: bool,
    #[serde(default)]
    pub has_particles: bool,
    #[serde(default)]
    pub has_vectors: bool,
    #[serde(default)]
    pub frame_count: usize,
}

/// Human-readable 3-part benchmark summary shown beside the 3D/2D WebGL viewport.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct VizSummary {
    pub model: String,
    pub computed: String,
    pub reference: String,
    pub badge: String,
    pub example_cmd: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vtu_file: Option<String>,
}

/// Domain-agnostic 2D/3D + steady/transient/modal visualization scene.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VizScene {
    pub id: String,
    pub title: String,
    pub category: String,
    pub dimension: u8,
    #[serde(default)]
    pub is_transient: bool,
    pub summary: VizSummary,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mesh: Option<VizMesh>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub particles: Option<VizParticles>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vectors: Option<VizVectors>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub loads: Option<VizLoadOverlay>,
    #[serde(default)]
    pub curves: Vec<VizCurvePanel>,
}

impl VizScene {
    /// Creates a minimal scene shell with summary metadata.
    pub fn new(
        id: impl Into<String>,
        title: impl Into<String>,
        category: impl Into<String>,
        dimension: u8,
        summary: VizSummary,
    ) -> Self {
        Self {
            id: id.into(),
            title: title.into(),
            category: category.into(),
            dimension,
            is_transient: false,
            summary,
            mesh: None,
            particles: None,
            vectors: None,
            loads: None,
            curves: Vec::new(),
        }
    }

    /// Returns the total number of animation frames present in this scene (at least 1).
    pub fn frame_count(&self) -> usize {
        let mut max_frames = 1usize;
        if let Some(mesh) = &self.mesh {
            max_frames = max_frames.max(mesh.disp_frames.len());
            max_frames = max_frames.max(mesh.frame_times.len());
            for sf in &mesh.scalar_fields {
                max_frames = max_frames.max(sf.frames.len());
            }
        }
        if let Some(particles) = &self.particles {
            max_frames = max_frames.max(particles.frames.len());
        }
        max_frames
    }

    /// Builds a manifest index entry for this scene.
    pub fn manifest_entry(&self, file: impl Into<String>) -> VizManifestEntry {
        VizManifestEntry {
            id: self.id.clone(),
            title: self.title.clone(),
            category: self.category.clone(),
            dimension: self.dimension,
            is_transient: self.is_transient || self.frame_count() > 1,
            is_modal: self.mesh.as_ref().map(|m| m.is_modal).unwrap_or(false),
            badge: self.summary.badge.clone(),
            file: file.into(),
            vtu_file: self.summary.vtu_file.clone(),
            has_mesh: self.mesh.is_some(),
            has_particles: self.particles.is_some(),
            has_vectors: self.vectors.is_some(),
            frame_count: self.frame_count(),
        }
    }

    /// Validates structural consistency and finiteness of all scene arrays.
    pub fn validate(&self) -> Result<(), VizPluginError> {
        if self.id.trim().is_empty() {
            return Err(VizPluginError::InvalidScene(
                "scene id must be non-empty".to_string(),
            ));
        }
        if self.dimension != 2 && self.dimension != 3 {
            return Err(VizPluginError::InvalidScene(format!(
                "scene dimension must be 2 or 3, got {}",
                self.dimension
            )));
        }

        if let Some(mesh) = &self.mesh {
            mesh.validate()?;
        }
        if let Some(particles) = &self.particles {
            particles.validate()?;
        }
        if let Some(vectors) = &self.vectors {
            vectors.validate()?;
        }
        if let Some(loads) = &self.loads {
            loads.validate()?;
        }
        for curve in &self.curves {
            curve.validate()?;
        }

        Ok(())
    }

    /// Validates and writes this scene as compact JSON to `path`, creating parent dirs if needed.
    pub fn write_json(&self, path: impl AsRef<Path>) -> Result<(), VizPluginError> {
        self.validate()?;
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string(self)?;
        fs::write(path, json)?;
        Ok(())
    }

    /// Validates and writes this scene as pretty-printed JSON to `path`.
    pub fn write_json_pretty(&self, path: impl AsRef<Path>) -> Result<(), VizPluginError> {
        self.validate()?;
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(path, json)?;
        Ok(())
    }

    /// Reads and validates a `VizScene` from a JSON file.
    pub fn from_json_file(path: impl AsRef<Path>) -> Result<Self, VizPluginError> {
        let text = fs::read_to_string(path)?;
        let scene: Self = serde_json::from_str(&text)?;
        scene.validate()?;
        Ok(scene)
    }
}

/// Surface mesh geometry with multi-frame scalar fields and nodal displacement frames.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct VizMesh {
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
    #[serde(default)]
    pub edges: Vec<[u32; 2]>,
    #[serde(default)]
    pub scalar_fields: Vec<VizScalarField>,
    #[serde(default)]
    pub disp_frames: Vec<Vec<[f32; 3]>>,
    #[serde(default)]
    pub is_modal: bool,
    #[serde(default)]
    pub frame_times: Vec<f32>,
    #[serde(default)]
    pub time_unit: String,
}

/// Nodal scalar field supporting steady (1 frame) or transient (N frames) playback.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VizScalarField {
    pub name: String,
    #[serde(default)]
    pub unit: String,
    pub min: f32,
    pub max: f32,
    pub frames: Vec<Vec<f32>>,
}

impl VizScalarField {
    /// Builds a scalar field from multiple frames and automatically computes finite `(min, max)`.
    pub fn from_frames(
        name: impl Into<String>,
        unit: impl Into<String>,
        frames: Vec<Vec<f32>>,
    ) -> Self {
        let mut min_v = f32::INFINITY;
        let mut max_v = f32::NEG_INFINITY;
        for frame in &frames {
            for &v in frame {
                if v.is_finite() {
                    min_v = min_v.min(v);
                    max_v = max_v.max(v);
                }
            }
        }
        if !min_v.is_finite() || !max_v.is_finite() {
            min_v = 0.0;
            max_v = 0.0;
        }
        Self {
            name: name.into(),
            unit: unit.into(),
            min: min_v,
            max: max_v,
            frames,
        }
    }

    /// Builds a single-frame steady scalar field.
    pub fn steady(name: impl Into<String>, unit: impl Into<String>, values: Vec<f32>) -> Self {
        Self::from_frames(name, unit, vec![values])
    }
}

impl VizMesh {
    /// Validates mesh indices, finiteness, and frame lengths.
    pub fn validate(&self) -> Result<(), VizPluginError> {
        let nv = self.vertices.len();
        for (i, v) in self.vertices.iter().enumerate() {
            if !v[0].is_finite() || !v[1].is_finite() || !v[2].is_finite() {
                return Err(VizPluginError::InvalidScene(format!(
                    "mesh vertex {i} has non-finite coordinates: {v:?}"
                )));
            }
        }
        for (ti, tri) in self.triangles.iter().enumerate() {
            for &idx in tri {
                if (idx as usize) >= nv {
                    return Err(VizPluginError::InvalidScene(format!(
                        "triangle {ti} references out-of-range vertex {idx} (num_vertices={nv})"
                    )));
                }
            }
        }
        for (ei, edge) in self.edges.iter().enumerate() {
            for &idx in edge {
                if (idx as usize) >= nv {
                    return Err(VizPluginError::InvalidScene(format!(
                        "edge {ei} references out-of-range vertex {idx} (num_vertices={nv})"
                    )));
                }
            }
        }
        for sf in &self.scalar_fields {
            if !sf.min.is_finite() || !sf.max.is_finite() {
                return Err(VizPluginError::InvalidScene(format!(
                    "scalar field '{}' has non-finite min/max ({}, {})",
                    sf.name, sf.min, sf.max
                )));
            }
            for (fi, frame) in sf.frames.iter().enumerate() {
                if frame.len() != nv {
                    return Err(VizPluginError::InvalidScene(format!(
                        "scalar field '{}' frame {fi} has {} values, expected {nv}",
                        sf.name,
                        frame.len()
                    )));
                }
                if frame.iter().any(|v| !v.is_finite()) {
                    return Err(VizPluginError::InvalidScene(format!(
                        "scalar field '{}' frame {fi} contains NaN or Inf",
                        sf.name
                    )));
                }
            }
        }
        for (fi, frame) in self.disp_frames.iter().enumerate() {
            if frame.len() != nv {
                return Err(VizPluginError::InvalidScene(format!(
                    "disp_frames[{fi}] has {} vectors, expected {nv}",
                    frame.len()
                )));
            }
            for d in frame {
                if !d[0].is_finite() || !d[1].is_finite() || !d[2].is_finite() {
                    return Err(VizPluginError::InvalidScene(format!(
                        "disp_frames[{fi}] contains NaN or Inf"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Returns the mesh axis-aligned bounding box `[[min_x, min_y, min_z], [max_x, max_y, max_z]]`.
    pub fn bounds(&self) -> [[f32; 3]; 2] {
        if self.vertices.is_empty() {
            return [[0.0; 3], [0.0; 3]];
        }
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for v in &self.vertices {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
        [lo, hi]
    }

    /// Builds a structured 3D Hex8 grid of `(nx, ny, nz)` elements spanning `origin .. origin + size`
    /// and extracts its exterior boundary surface triangles and edges.
    ///
    /// Vertex ordering: `id(ix, iy, iz) = (iz * (ny + 1) + iy) * (nx + 1) + ix`.
    pub fn from_hex8_grid(
        nx: usize,
        ny: usize,
        nz: usize,
        origin: [f32; 3],
        size: [f32; 3],
    ) -> Self {
        let nx1 = nx + 1;
        let ny1 = ny + 1;
        let nz1 = nz + 1;
        let mut vertices = Vec::with_capacity(nx1 * ny1 * nz1);
        for iz in 0..nz1 {
            let z = origin[2] + size[2] * (iz as f32 / nz.max(1) as f32);
            for iy in 0..ny1 {
                let y = origin[1] + size[1] * (iy as f32 / ny.max(1) as f32);
                for ix in 0..nx1 {
                    let x = origin[0] + size[0] * (ix as f32 / nx.max(1) as f32);
                    vertices.push([x, y, z]);
                }
            }
        }
        let idx = |ix: usize, iy: usize, iz: usize| -> u32 {
            ((iz * ny1 + iy) * nx1 + ix) as u32
        };
        let mut hexes = Vec::with_capacity(nx * ny * nz);
        for iz in 0..nz {
            for iy in 0..ny {
                for ix in 0..nx {
                    hexes.push([
                        idx(ix, iy, iz),
                        idx(ix + 1, iy, iz),
                        idx(ix + 1, iy + 1, iz),
                        idx(ix, iy + 1, iz),
                        idx(ix, iy, iz + 1),
                        idx(ix + 1, iy, iz + 1),
                        idx(ix + 1, iy + 1, iz + 1),
                        idx(ix, iy + 1, iz + 1),
                    ]);
                }
            }
        }
        Self::from_hex8_cells(vertices, &hexes)
    }

    /// Builds a structured 2D Quad4 grid in the XY plane (`z = 0`).
    ///
    /// Vertex ordering: `id(ix, iy) = iy * (nx + 1) + ix`.
    pub fn from_quad4_grid(nx: usize, ny: usize, origin: [f32; 2], size: [f32; 2]) -> Self {
        let nx1 = nx + 1;
        let ny1 = ny + 1;
        let mut vertices = Vec::with_capacity(nx1 * ny1);
        for iy in 0..ny1 {
            let y = origin[1] + size[1] * (iy as f32 / ny.max(1) as f32);
            for ix in 0..nx1 {
                let x = origin[0] + size[0] * (ix as f32 / nx.max(1) as f32);
                vertices.push([x, y, 0.0]);
            }
        }
        let idx = |ix: usize, iy: usize| -> u32 { (iy * nx1 + ix) as u32 };
        let mut quads = Vec::with_capacity(nx * ny);
        for iy in 0..ny {
            for ix in 0..nx {
                quads.push([
                    idx(ix, iy),
                    idx(ix + 1, iy),
                    idx(ix + 1, iy + 1),
                    idx(ix, iy + 1),
                ]);
            }
        }
        Self::from_quad4_cells(vertices, &quads)
    }

    /// Extracts exterior boundary triangles and wireframe edges from a list of 8-node hexahedra.
    ///
    /// Interior shared faces between adjacent hexes are automatically culled so the WebGL
    /// viewport renders a clean watertight surface shell while keeping original vertex indices
    /// intact for nodal scalar and displacement fields.
    pub fn from_hex8_cells(vertices: Vec<[f32; 3]>, hexes: &[[u32; 8]]) -> Self {
        // Outward-facing quad faces for standard VTK/FEM Hex8 numbering:
        // bottom (0,1,2,3) CCW, top (4,5,6,7) CCW.
        const HEX_FACES: [[usize; 4]; 6] = [
            [0, 3, 2, 1], // -Z bottom
            [4, 5, 6, 7], // +Z top
            [0, 1, 5, 4], // -Y front
            [3, 7, 6, 2], // +Y back
            [0, 4, 7, 3], // -X left
            [1, 2, 6, 5], // +X right
        ];

        let mut face_counts: BTreeMap<[u32; 4], (usize, [u32; 4])> = BTreeMap::new();
        for hex in hexes {
            for lf in &HEX_FACES {
                let quad = [hex[lf[0]], hex[lf[1]], hex[lf[2]], hex[lf[3]]];
                let mut key = quad;
                key.sort_unstable();
                face_counts
                    .entry(key)
                    .and_modify(|(count, _)| *count += 1)
                    .or_insert((1, quad));
            }
        }

        let mut triangles = Vec::new();
        let mut edge_set: BTreeSet<[u32; 2]> = BTreeSet::new();
        for (count, q) in face_counts.into_values() {
            if count == 1 {
                triangles.push([q[0], q[1], q[2]]);
                triangles.push([q[0], q[2], q[3]]);
                insert_edge(&mut edge_set, q[0], q[1]);
                insert_edge(&mut edge_set, q[1], q[2]);
                insert_edge(&mut edge_set, q[2], q[3]);
                insert_edge(&mut edge_set, q[3], q[0]);
            }
        }

        Self {
            vertices,
            triangles,
            edges: edge_set.into_iter().collect(),
            ..Default::default()
        }
    }

    /// Extracts exterior boundary triangles and wireframe edges from a list of 4-node tetrahedra.
    pub fn from_tet4_cells(vertices: Vec<[f32; 3]>, tets: &[[u32; 4]]) -> Self {
        const TET_FACES: [[usize; 3]; 4] = [
            [0, 2, 1],
            [0, 1, 3],
            [0, 3, 2],
            [1, 2, 3],
        ];
        let mut face_counts: BTreeMap<[u32; 3], (usize, [u32; 3])> = BTreeMap::new();
        for tet in tets {
            for lf in &TET_FACES {
                let tri = [tet[lf[0]], tet[lf[1]], tet[lf[2]]];
                let mut key = tri;
                key.sort_unstable();
                face_counts
                    .entry(key)
                    .and_modify(|(count, _)| *count += 1)
                    .or_insert((1, tri));
            }
        }

        let mut triangles = Vec::new();
        let mut edge_set: BTreeSet<[u32; 2]> = BTreeSet::new();
        for (count, t) in face_counts.into_values() {
            if count == 1 {
                triangles.push(t);
                insert_edge(&mut edge_set, t[0], t[1]);
                insert_edge(&mut edge_set, t[1], t[2]);
                insert_edge(&mut edge_set, t[2], t[0]);
            }
        }

        Self {
            vertices,
            triangles,
            edges: edge_set.into_iter().collect(),
            ..Default::default()
        }
    }

    /// Triangulates a list of 4-node quadrilaterals (`[n0, n1, n2, n3]`) and collects unique edges.
    pub fn from_quad4_cells(vertices: Vec<[f32; 3]>, quads: &[[u32; 4]]) -> Self {
        let mut triangles = Vec::with_capacity(quads.len() * 2);
        let mut edge_set: BTreeSet<[u32; 2]> = BTreeSet::new();
        for q in quads {
            triangles.push([q[0], q[1], q[2]]);
            triangles.push([q[0], q[2], q[3]]);
            insert_edge(&mut edge_set, q[0], q[1]);
            insert_edge(&mut edge_set, q[1], q[2]);
            insert_edge(&mut edge_set, q[2], q[3]);
            insert_edge(&mut edge_set, q[3], q[0]);
        }
        Self {
            vertices,
            triangles,
            edges: edge_set.into_iter().collect(),
            ..Default::default()
        }
    }

    /// Triangulates 8-node serendipity quadrilaterals (`[c0,c1,c2,c3, m01,m12,m23,m30]`)
    /// into 6 triangles per quad so curved midside geometry is preserved in WebGL.
    pub fn from_quad8_cells(vertices: Vec<[f32; 3]>, quads: &[[u32; 8]]) -> Self {
        let mut triangles = Vec::with_capacity(quads.len() * 6);
        let mut edge_set: BTreeSet<[u32; 2]> = BTreeSet::new();
        for q in quads {
            triangles.push([q[0], q[4], q[7]]);
            triangles.push([q[4], q[1], q[5]]);
            triangles.push([q[5], q[2], q[6]]);
            triangles.push([q[6], q[3], q[7]]);
            triangles.push([q[4], q[5], q[6]]);
            triangles.push([q[4], q[6], q[7]]);

            insert_edge(&mut edge_set, q[0], q[4]);
            insert_edge(&mut edge_set, q[4], q[1]);
            insert_edge(&mut edge_set, q[1], q[5]);
            insert_edge(&mut edge_set, q[5], q[2]);
            insert_edge(&mut edge_set, q[2], q[6]);
            insert_edge(&mut edge_set, q[6], q[3]);
            insert_edge(&mut edge_set, q[3], q[7]);
            insert_edge(&mut edge_set, q[7], q[0]);
        }
        Self {
            vertices,
            triangles,
            edges: edge_set.into_iter().collect(),
            ..Default::default()
        }
    }

    /// Builds a `VizMesh` from 3-node triangles and collects unique wireframe edges.
    pub fn from_tri3_cells(vertices: Vec<[f32; 3]>, tris: &[[u32; 3]]) -> Self {
        let mut edge_set: BTreeSet<[u32; 2]> = BTreeSet::new();
        for t in tris {
            insert_edge(&mut edge_set, t[0], t[1]);
            insert_edge(&mut edge_set, t[1], t[2]);
            insert_edge(&mut edge_set, t[2], t[0]);
        }
        Self {
            vertices,
            triangles: tris.to_vec(),
            edges: edge_set.into_iter().collect(),
            ..Default::default()
        }
    }
}

fn insert_edge(set: &mut BTreeSet<[u32; 2]>, a: u32, b: u32) {
    if a <= b {
        set.insert([a, b]);
    } else {
        set.insert([b, a]);
    }
}

/// Multi-frame 2D/3D particle cloud (e.g., MPM material points).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VizParticles {
    pub radius: f32,
    #[serde(default)]
    pub frame_times: Vec<f32>,
    #[serde(default)]
    pub time_unit: String,
    pub frames: Vec<VizParticleFrame>,
    #[serde(default)]
    pub scalar_name: String,
    #[serde(default)]
    pub scalar_unit: String,
    pub scalar_min: f32,
    pub scalar_max: f32,
    pub bounds: [[f32; 3]; 2],
}

/// Single time frame of particle positions and associated scalar values.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VizParticleFrame {
    pub positions: Vec<[f32; 3]>,
    pub scalars: Vec<f32>,
}

impl VizParticles {
    /// Automatically computes `scalar_min`, `scalar_max`, and `bounds` from particle frames.
    pub fn from_frames(
        radius: f32,
        scalar_name: impl Into<String>,
        scalar_unit: impl Into<String>,
        frame_times: Vec<f32>,
        time_unit: impl Into<String>,
        frames: Vec<VizParticleFrame>,
    ) -> Self {
        let mut s_min = f32::INFINITY;
        let mut s_max = f32::NEG_INFINITY;
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for fr in &frames {
            for p in &fr.positions {
                for k in 0..3 {
                    if p[k].is_finite() {
                        lo[k] = lo[k].min(p[k]);
                        hi[k] = hi[k].max(p[k]);
                    }
                }
            }
            for &s in &fr.scalars {
                if s.is_finite() {
                    s_min = s_min.min(s);
                    s_max = s_max.max(s);
                }
            }
        }
        if !s_min.is_finite() || !s_max.is_finite() {
            s_min = 0.0;
            s_max = 0.0;
        }
        if !lo[0].is_finite() {
            lo = [0.0; 3];
            hi = [1.0; 3];
        }
        Self {
            radius,
            frame_times,
            time_unit: time_unit.into(),
            frames,
            scalar_name: scalar_name.into(),
            scalar_unit: scalar_unit.into(),
            scalar_min: s_min,
            scalar_max: s_max,
            bounds: [lo, hi],
        }
    }

    /// Validates particle frames and bounds.
    pub fn validate(&self) -> Result<(), VizPluginError> {
        if !self.radius.is_finite() || self.radius <= 0.0 {
            return Err(VizPluginError::InvalidScene(format!(
                "particles radius must be finite and positive, got {}",
                self.radius
            )));
        }
        if !self.scalar_min.is_finite() || !self.scalar_max.is_finite() {
            return Err(VizPluginError::InvalidScene(
                "particles scalar_min/scalar_max must be finite".to_string(),
            ));
        }
        for (fi, fr) in self.frames.iter().enumerate() {
            if !fr.scalars.is_empty() && fr.scalars.len() != fr.positions.len() {
                return Err(VizPluginError::InvalidScene(format!(
                    "particle frame {fi} has {} positions but {} scalars",
                    fr.positions.len(),
                    fr.scalars.len()
                )));
            }
            for p in &fr.positions {
                if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
                    return Err(VizPluginError::InvalidScene(format!(
                        "particle frame {fi} has non-finite position"
                    )));
                }
            }
            if fr.scalars.iter().any(|v| !v.is_finite()) {
                return Err(VizPluginError::InvalidScene(format!(
                    "particle frame {fi} has non-finite scalar"
                )));
            }
        }
        Ok(())
    }
}

/// 2D/3D vector arrow cloud (e.g., FVM velocity field).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VizVectors {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub unit: String,
    pub origins: Vec<[f32; 3]>,
    pub dirs: Vec<[f32; 3]>,
    pub magnitudes: Vec<f32>,
    pub scale: f32,
}

impl VizVectors {
    /// Builds a `VizVectors` from origins and raw 3D velocity/vector components,
    /// computing unit directions and magnitudes automatically.
    pub fn from_raw_vectors(
        name: impl Into<String>,
        unit: impl Into<String>,
        origins: Vec<[f32; 3]>,
        raw_vecs: &[[f32; 3]],
        scale: f32,
    ) -> Self {
        let mut dirs = Vec::with_capacity(raw_vecs.len());
        let mut magnitudes = Vec::with_capacity(raw_vecs.len());
        for v in raw_vecs {
            let mag = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            magnitudes.push(mag);
            if mag > 1e-12 {
                dirs.push([v[0] / mag, v[1] / mag, v[2] / mag]);
            } else {
                dirs.push([0.0, 0.0, 0.0]);
            }
        }
        Self {
            name: name.into(),
            unit: unit.into(),
            origins,
            dirs,
            magnitudes,
            scale,
        }
    }

    /// Validates vector array consistency and finiteness.
    pub fn validate(&self) -> Result<(), VizPluginError> {
        let n = self.origins.len();
        if self.dirs.len() != n || self.magnitudes.len() != n {
            return Err(VizPluginError::InvalidScene(format!(
                "vectors length mismatch: origins={n}, dirs={}, magnitudes={}",
                self.dirs.len(),
                self.magnitudes.len()
            )));
        }
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(VizPluginError::InvalidScene(format!(
                "vectors scale must be finite and positive, got {}",
                self.scale
            )));
        }
        for i in 0..n {
            let o = self.origins[i];
            let d = self.dirs[i];
            let m = self.magnitudes[i];
            if !o[0].is_finite()
                || !o[1].is_finite()
                || !o[2].is_finite()
                || !d[0].is_finite()
                || !d[1].is_finite()
                || !d[2].is_finite()
                || !m.is_finite()
            {
                return Err(VizPluginError::InvalidScene(format!(
                    "vector {i} contains NaN or Inf"
                )));
            }
        }
        Ok(())
    }
}

/// 2D/3D applied load arrows & boundary-condition support markers overlay.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct VizLoadOverlay {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub unit: String,
    /// Visual style hint: `"force"`, `"pressure"`, `"traction"`, `"gravity"`, or `"velocity"`.
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub origins: Vec<[f32; 3]>,
    #[serde(default)]
    pub dirs: Vec<[f32; 3]>,
    #[serde(default)]
    pub magnitudes: Vec<f32>,
    /// Optional explicit arrow length (`<= 0.0` = automatic fraction of scene bounding radius).
    #[serde(default)]
    pub scale: f32,
    /// When `true`, arrowhead tip touches `origin` (inward pushing force/pressure);
    /// when `false`, arrow tail starts at `origin` (outward tension/lift/velocity).
    #[serde(default)]
    pub tip_at_origin: bool,
    /// Optional 3D positions of clamped / constrained support nodes (rendered as green BC glyphs).
    #[serde(default)]
    pub supports: Vec<[f32; 3]>,
}

impl VizLoadOverlay {
    /// Validates load overlay array lengths and finiteness.
    pub fn validate(&self) -> Result<(), VizPluginError> {
        let n = self.origins.len();
        if self.dirs.len() != n || self.magnitudes.len() != n {
            return Err(VizPluginError::InvalidScene(format!(
                "loads length mismatch: origins={n}, dirs={}, magnitudes={}",
                self.dirs.len(),
                self.magnitudes.len()
            )));
        }
        if !self.scale.is_finite() || self.scale < 0.0 {
            return Err(VizPluginError::InvalidScene(format!(
                "loads scale must be finite and >= 0, got {}",
                self.scale
            )));
        }
        for i in 0..n {
            let o = self.origins[i];
            let d = self.dirs[i];
            let m = self.magnitudes[i];
            if !o[0].is_finite()
                || !o[1].is_finite()
                || !o[2].is_finite()
                || !d[0].is_finite()
                || !d[1].is_finite()
                || !d[2].is_finite()
                || !m.is_finite()
            {
                return Err(VizPluginError::InvalidScene(format!(
                    "load arrow {i} contains NaN or Inf"
                )));
            }
        }
        for (i, s) in self.supports.iter().enumerate() {
            if !s[0].is_finite() || !s[1].is_finite() || !s[2].is_finite() {
                return Err(VizPluginError::InvalidScene(format!(
                    "support marker {i} contains NaN or Inf"
                )));
            }
        }
        Ok(())
    }
}

/// Synchronized 2D comparison chart panel rendered beside the 3D/2D WebGL canvas.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VizCurvePanel {
    pub title: String,
    pub x_label: String,
    pub y_label: String,
    #[serde(default)]
    pub y_log: bool,
    pub series: Vec<VizCurveSeries>,
    /// Optional x-coordinate for each animation frame `k` to render a live red vertical cursor.
    #[serde(default)]
    pub frame_cursor_x: Vec<f32>,
}

impl VizCurvePanel {
    /// Validates all curve series lengths and finiteness.
    pub fn validate(&self) -> Result<(), VizPluginError> {
        for s in &self.series {
            if s.x.len() != s.y.len() {
                return Err(VizPluginError::InvalidScene(format!(
                    "curve '{}' series '{}' has {} x points vs {} y points",
                    self.title,
                    s.name,
                    s.x.len(),
                    s.y.len()
                )));
            }
            if s.x.iter().any(|v| !v.is_finite()) || s.y.iter().any(|v| !v.is_finite()) {
                return Err(VizPluginError::InvalidScene(format!(
                    "curve '{}' series '{}' contains NaN or Inf",
                    self.title, s.name
                )));
            }
        }
        if self.frame_cursor_x.iter().any(|v| !v.is_finite()) {
            return Err(VizPluginError::InvalidScene(format!(
                "curve '{}' frame_cursor_x contains NaN or Inf",
                self.title
            )));
        }
        Ok(())
    }
}

/// Single plotted series inside a `VizCurvePanel`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct VizCurveSeries {
    pub name: String,
    pub x: Vec<f32>,
    pub y: Vec<f32>,
    /// Line rendering style: `"line"`, `"dashed"`, or `"dots"`.
    #[serde(default = "default_curve_style")]
    pub style: String,
    /// CSS color string (e.g. `"#2563eb"`).
    #[serde(default = "default_curve_color")]
    pub color: String,
}
