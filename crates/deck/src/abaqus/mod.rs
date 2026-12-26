//! Abaqus `.inp` bidirectional importer and exporter (Tier 1).

pub mod exporter;
pub mod importer;
pub mod parser;

pub use exporter::AbaqusExporter;
pub use importer::AbaqusImporter;
