//! Domain-agnostic 2D/3D WebGL & VTK/ParaView visualization plugin (`viz.webgl_vtk_exporter`).
//!
//! Strictly adheres to the L5 razor-thin firewall: depends ONLY on L1 `kernel`
//! (zero `kits`, `continuum`, `fem-ir`, `plugin-*`, or `control` dependencies).

pub mod html;
pub mod scene;
pub mod vtk;

pub use html::{
    render_gallery_launcher_html, render_standalone_scene_html, viewer_url,
    write_gallery_launcher_html, write_standalone_scene_html,
};
pub use scene::{
    VizCurvePanel, VizCurveSeries, VizLoadOverlay, VizManifest, VizManifestEntry, VizMesh,
    VizParticleFrame, VizParticles, VizScalarField, VizScene, VizSummary, VizVectors,
};
pub use vtk::{
    mesh_to_vtu_xml, particles_to_vtp_xml, scene_to_vtu_xml, vectors_to_vtp_xml, write_scene_vtu,
    write_vectors_vtp, write_vtp, write_vtu,
};

use std::collections::BTreeSet;

use kernel::plugin::{
    CommSideEffect, PluginDescriptor, PluginLifecycle, PluginRegistry, ThreadSafety,
};
use kernel::telemetry::{DiagnosticError, KernelResult};
use thiserror::Error;

/// Plugin identifier for the WebGL + VTK visualization exporter.
pub const VIZ_EXPORTER_ID: &str = "viz.webgl_vtk_exporter";

/// Plugin slot for visualization exporters.
pub const VIZ_SLOT: &str = "viz_exporter";

/// Error domain for `plugin-viz`.
pub const DOMAIN_VIZ: &str = "plugin.viz";

/// Errors raised during scene validation, JSON serialization, VTK XML export, or HTML emission.
#[derive(Debug, Error)]
pub enum VizPluginError {
    #[error("Visualization I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("Visualization JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Invalid visualization scene: {0}")]
    InvalidScene(String),
    #[error("Frame index {frame} out of range (available frames: {available})")]
    FrameOutOfRange { frame: usize, available: usize },
}

impl From<VizPluginError> for DiagnosticError {
    fn from(err: VizPluginError) -> Self {
        let code = match &err {
            VizPluginError::Io(_) => "VIZ_IO_ERROR",
            VizPluginError::Json(_) => "VIZ_JSON_ERROR",
            VizPluginError::InvalidScene(_) => "VIZ_INVALID_SCENE",
            VizPluginError::FrameOutOfRange { .. } => "VIZ_FRAME_OUT_OF_RANGE",
        };
        DiagnosticError::new(DOMAIN_VIZ, code, err.to_string())
    }
}

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

/// Static `PluginDescriptor` for `viz.webgl_vtk_exporter`.
pub fn viz_exporter_descriptor() -> PluginDescriptor {
    let mut desc = PluginDescriptor::new(
        VIZ_EXPORTER_ID,
        VIZ_SLOT,
        crate_version(),
        "Domain-agnostic 2D/3D WebGL scene JSON, ParaView VTK (.vtu/.vtp), and HTML launcher exporter",
    );
    desc.provides = vec![
        VIZ_SLOT.to_string(),
        "viz.webgl_json".to_string(),
        "viz.vtk_xml".to_string(),
        "viz.html_launcher".to_string(),
    ];
    desc.write_slots = BTreeSet::from(["viz_scene".to_string()]);
    desc.deterministic = true;
    desc.comm_side_effects = CommSideEffect::None;
    desc.thread_safety = ThreadSafety::SendSync;
    desc.lifecycle = PluginLifecycle::Invocation;
    desc
}

/// Returns all static `PluginDescriptor`s exposed by `plugin-viz`.
pub fn plugin_descriptors() -> Vec<PluginDescriptor> {
    vec![viz_exporter_descriptor()]
}

/// Registers all `plugin-viz` descriptors into a `PluginRegistry`.
pub fn register_plugins(registry: &mut PluginRegistry) -> KernelResult<()> {
    for desc in plugin_descriptors() {
        registry.register(desc)?;
    }
    Ok(())
}
