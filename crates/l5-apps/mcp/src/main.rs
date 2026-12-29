//! Stdio JSON-RPC 2.0 binary entry point (`rustulation-mcp`).
//!
//! Reads newline-delimited MCP JSON-RPC 2.0 requests from `stdin` and writes
//! newline-delimited JSON-RPC 2.0 responses strictly to `stdout`. Any diagnostic
//! messages are written exclusively to `stderr` so `stdout` is never polluted.

use std::io;
use std::process::ExitCode;

use mcp::McpServer;

fn main() -> ExitCode {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut server = McpServer::new();

    if let Err(err) = server.serve_stdio(stdin.lock(), stdout.lock()) {
        eprintln!("rustulation-mcp fatal I/O error: {err}");
        return ExitCode::FAILURE;
    }

    ExitCode::SUCCESS
}
