//! Variational and CAE core protocols: `MeshIR`, `CaseIR`, heterogeneous `DofLayout`,
//! `PhysicalSystem`/`ReducedSystem`/`RecoveryStack`, three-stage solvers, and builtin meshes.

pub mod builtin;
pub mod case;
pub mod dof;
pub mod mesh;
pub mod solver;
pub mod system;

pub use case::*;
pub use dof::*;
pub use mesh::*;
pub use solver::*;
pub use system::*;
