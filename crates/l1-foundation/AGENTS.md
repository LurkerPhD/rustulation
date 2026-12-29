# L1 Foundation & Protocol (`crates/l1-foundation/`)

## Scope
Domain-agnostic microkernel primitives only:
- DataPlane (`FieldBuffer`, `CscMatrix`, `CsrMatrix`, `SparsityPattern`, `LocationTag`)
- Versioning & DAG (`VersionChain`, `PassMetadata`)
- Telemetry, opt-in self-profiling hook (`kernel::profiler`), `CommBackend`, `CancellationToken`, `Budget`
- Orchestration skeletons (`StateBag`, `StateArtifact`, `WorkflowOperator`, `OperatorRegistry`, `OperatorContext`, `DomainAdapter`, `DomainTransactionSession`)
- Stable C-ABI headers (`kernel::abi`)

## Hard Rules (Mechanically Enforced)
1. **Zero workspace dependencies** (`crates/l1-foundation/*` may NOT depend on `l2-math`, `l3-physics`, `l4-methods`, or `l5-apps`).
2. `kernel/Cargo.toml` external dependencies are strictly capped at `{serde, serde_json, rayon, thiserror}`.
3. **Zero physics, continuum, mesh, element, or domain-IO terms** (`Stress`, `EngineeringStrain`, `ConstitutiveModel`, `GaussPoint`, `MeshIR`, `CaseIR`, `DofOwner`, `ElementBlock`, `Rank`).
4. Domain-specific IO (`.bdf`/`.inp` deck parsers, VTU/XDMF exporters) MUST live in `l4-methods/`, never here.

## Layer Hard Gate
- Run before any commit touching L1: `python3 crates/l1-foundation/gate.py`
