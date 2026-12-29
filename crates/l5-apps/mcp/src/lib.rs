//! Thin Model Context Protocol (MCP) JSON-RPC 2.0 stdio server shell over `crates/control`
//! (`docs/architecture.md` §2 & §8.3).
//!
//! Strictly adheres to the compile-time dependency firewall: depends ONLY on `control`,
//! `kernel`, `kits`, `deck`, `serde`, and `serde_json` — zero direct solver, FEM, IO, or
//! Python dependencies.

pub mod diagnosis;
pub mod server;

pub use diagnosis::{diagnose_tool_failure, AgentRecovery, NextToolHint};
pub use server::{
    McpServer, DOMAIN_MCP, MCP_PROTOCOL_VERSION, MCP_SERVER_NAME, TOOL_NAMES,
};

/// Returns the crate version string.
pub fn crate_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}
