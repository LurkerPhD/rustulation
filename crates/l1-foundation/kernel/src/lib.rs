//! L1 Pure Microkernel for Rustulation.
//!
//! Strictly domain-agnostic: zero physics/mechanics concepts and zero solver, mesh,
//! IO, UI, or Python dependencies.

pub mod abi;
pub mod comm;
pub mod dag;
pub mod data_plane;
pub mod domain;
pub mod operator;
pub mod pass;
pub mod plugin;
pub mod profiler;
pub mod selection;
pub mod session;
pub mod state_bag;
pub mod telemetry;
