//! Wave 9 (`P2` Remaining v1.2 Architecture Extensions from `docs/architecture.md` §8.1–§8.4)
//! acceptance verification suite:
//! 1. `ExprIR` AST -> bytecode -> `eval_batch` (10,000 points, exact analytical match < 1e-14,
//!    JSON round-trip, deterministic hash, NaN/div-by-zero rejection).
//! 2. `run_step_chunk`: 10,000 explicit central-difference steps in 1 chunk (< 50ms),
//!    exact `until_time` stopping, exact `StopCondition` guard triggering, and
//!    `CancellationToken` cooperative abort.
//! 3. `DomainAdapter`: both `FemDomainAdapter` AND non-FEM `FvmDomainAdapter` executing
//!    catalog/preview/apply/diff/rollback over `StateBag`.
//! 4. `CAbiConstitutiveAdapter`: `extern "C"` elastic constitutive plugin registered and
//!    running end-to-end through `FemAssembler` + `SOL 101` matching native Rust `Elastic`
//!    to < 1e-14, PLUS ABI version mismatch rejection and faulty NaN output rejection.

use std::any::Any;
use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Instant;

use control::{
    build_builtin_case, default_domain_adapter_registry, BuiltinModelSpec, DomainAdapter,
    DomainCatalog, DomainEntityEntry, DomainMutationPreview, DomainTransactionSession,
    EntitySelector, FemCaseArtifact, FemDomainAdapter, FemMutationExt, GenericMutation,
    MeshArtifact, ModelMutation, MutationDiff, MutationDiffEntry, StateArtifact, StateBag,
    StateDiff, SLOT_MODEL_MESH,
};
use kernel::abi::{
    validate_abi_header, ConstitutiveBatchAbiArgs, PluginAbiHeader, ABI_ERR_INVALID_ARGS,
    ABI_ERR_UNSUPPORTED_MODE, ABI_FLAG_DETERMINISTIC, ABI_FLAG_SYMMETRIC_TANGENT,
    ABI_FLAG_THREAD_SAFE, ABI_MODE_PLANE_STRAIN, ABI_MODE_PLANE_STRESS, ABI_MODE_SOLID_3D, ABI_OK,
    RUSTULATION_C_ABI_VERSION,
};
use kernel::data_plane::MatrixStorage;
use kernel::pass::VersionChain;
use kernel::plugin::PluginRegistry;
use kernel::session::CancellationToken;
use kernel::telemetry::{DiagnosticError, ErrorCode, KernelResult};
use kits::continuum::{
    AnalysisMode, ConstitutiveBatchInput, ConstitutiveBatchOutput, ConstitutiveModel,
    EngineeringStrain, MaterialStateLayout, Stress,
};
use kits::diagnostics::DomainErrorCode;
use kits::expr::{EvalContext, ExprIR};
use kits::time::{
    run_step_chunk, ChunkConfig, ExplicitCentralDiffStepper, StopCondition, StopReason,
    TimeStepper,
};
use fem_ir::{RecoveryStack, SystemPass};
use plugin_fem::{FemAssembler, FemAssemblyConfig};
use plugin_materials::{CAbiConstitutiveAdapter, Elastic};
use plugin_solvers::{FaerLltConfig, FaerLltSolver, SpcEliminationPass};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

// ============================================================================
// 1. Lightweight Serializable `ExprIR` + Vectorized SoA Batch Evaluation
// ============================================================================

#[test]
fn p2_1_expr_ir_10000_points_exact_json_hash_and_error_rejection() {
    // Rich expression exercising all operator classes: trig, exp, sqrt, abs, pow, min, max,
    // step, clamp, spatial coords (X,Y,Z), time (T), displacement (Ux,Uy,Uz), and Named vars.
    let expr = ExprIR::x()
        .mul(ExprIR::named("kx"))
        .sin()
        .mul(ExprIR::y().mul(ExprIR::named("ky")).cos())
        .add(
            ExprIR::t()
                .neg()
                .mul(ExprIR::named("decay"))
                .exp()
                .mul(ExprIR::z().abs().add(ExprIR::constant(1.0)).sqrt()),
        )
        .add(
            ExprIR::ux()
                .pow(ExprIR::constant(2.0))
                .add(ExprIR::uy().min(ExprIR::uz()))
                .mul(ExprIR::x().sub(ExprIR::constant(0.5)).step()),
        )
        .max(ExprIR::constant(-5.0))
        .clamp(ExprIR::constant(-4.0), ExprIR::constant(4.0));

    // Deterministic canonical content hash & lossless JSON round-trip.
    let hash_a = expr.content_hash();
    let json_str = serde_json::to_string(&expr).expect("serialize ExprIR");
    let reloaded: ExprIR = serde_json::from_str(&json_str).expect("deserialize ExprIR");
    assert_eq!(reloaded, expr);
    assert_eq!(reloaded.content_hash(), hash_a);

    // Distinct expression produces a different hash.
    let other_expr = expr.clone().add(ExprIR::constant(1.0));
    assert_ne!(other_expr.content_hash(), hash_a);

    let compiled = reloaded.compile().expect("compile ExprIR");
    assert_eq!(compiled.content_hash(), hash_a);

    // Evaluate over 10,000 points and verify exact analytical match (< 1e-14).
    const N: usize = 10_000;
    let mut coords = Vec::with_capacity(N);
    let mut u = Vec::with_capacity(N);
    for i in 0..N {
        let f = (i as f64) / (N as f64);
        coords.push([f * 2.0, -1.0 + 3.0 * f, (f - 0.5) * 4.0]);
        u.push([0.1 * (f * 5.0).sin(), 0.2 * f, -0.15 * (1.0 - f)]);
    }
    let t = 0.75;
    let named = BTreeMap::from([
        ("kx".to_string(), 1.7),
        ("ky".to_string(), 2.3),
        ("decay".to_string(), 0.4),
    ]);
    let mut out = vec![0.0; N];

    compiled
        .eval_batch(&coords, t, Some(&u), &named, &mut out)
        .expect("eval_batch 10k points");

    let mut max_err = 0.0_f64;
    for i in 0..N {
        let [x, y, z] = coords[i];
        let [ux, uy, uz] = u[i];
        let step_val = if x - 0.5 >= 0.0 { 1.0 } else { 0.0 };
        let exact = ((x * 1.7).sin() * (y * 2.3).cos()
            + (-t * 0.4).exp() * (z.abs() + 1.0).sqrt()
            + (ux.powf(2.0) + uy.min(uz)) * step_val)
            .max(-5.0)
            .clamp(-4.0, 4.0);
        max_err = max_err.max((out[i] - exact).abs());
    }
    assert!(
        max_err < 1e-14,
        "10,000-point eval_batch max error {max_err:.3e} >= 1e-14"
    );

    // Scalar evaluation matches batch element 0 identically.
    let s0 = compiled
        .eval_scalar(&EvalContext {
            coords: coords[0],
            t,
            u: Some(u[0]),
            named: Some(&named),
        })
        .expect("eval_scalar");
    assert!((s0 - out[0]).abs() < 1e-15);

    // NaN / Inf / division-by-zero rejection.
    let err_nan_const = ExprIR::constant(f64::NAN).compile().unwrap_err();
    assert_eq!(
        err_nan_const.code.as_str(),
        DomainErrorCode::NonFiniteValue.as_str()
    );

    let div_by_x = ExprIR::constant(10.0).div(ExprIR::x()).compile().unwrap();
    let mut small_out = [0.0; 2];
    let err_div0 = div_by_x
        .eval_batch(
            &[[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
            0.0,
            None,
            &BTreeMap::new(),
            &mut small_out,
        )
        .unwrap_err();
    assert_eq!(
        err_div0.code.as_str(),
        DomainErrorCode::NonFiniteValue.as_str()
    );
    assert_eq!(err_div0.context.get("point_index"), Some(&json!(1)));

    let err_nan_coord = compiled
        .eval_batch(
            &[[f64::NAN, 0.0, 0.0]],
            0.0,
            Some(&[[0.0; 3]]),
            &named,
            &mut [0.0; 1],
        )
        .unwrap_err();
    assert_eq!(
        err_nan_coord.code.as_str(),
        DomainErrorCode::NonFiniteValue.as_str()
    );
}

// ============================================================================
// 2. Domain-Agnostic Time-Stepping & Chunked Rust-Side Execution Protocol
// ============================================================================

#[test]
fn p2_2_run_step_chunk_10000_steps_until_time_guards_and_cancellation() {
    // (a) 10,000 explicit central-difference steps of a 4-DOF coupled chain in 1 chunk (< 50ms)
    //     verifying symplectic energy conservation and stability check.
    let mut chain = ExplicitCentralDiffStepper::new_chain(
        vec![1.0, 1.2, 0.9, 1.1],
        vec![100.0, 80.0, 90.0, 70.0],
        vec![0.1, -0.05, 0.08, -0.04],
        vec![0.0, 0.2, -0.1, 0.05],
    )
    .expect("construct 4-DOF chain stepper");
    let dt_crit = chain.critical_dt();
    assert!(dt_crit > 0.0 && dt_crit.is_finite());

    // Verify CFL stability check rejects dt >= 2 / omega_max.
    let unstable_err = run_step_chunk(
        &mut chain,
        &ChunkConfig {
            max_steps: 5,
            until_time: None,
            dt: dt_crit * 1.01,
            max_wall_ms: None,
        },
        &[],
        None,
    )
    .unwrap_err();
    assert_eq!(unstable_err.code.as_str(), ErrorCode::NUMERICAL_FAILURE);

    let dt = dt_crit * 0.05;
    let t0 = Instant::now();
    let outcome = run_step_chunk(
        &mut chain,
        &ChunkConfig {
            max_steps: 10_000,
            until_time: None,
            dt,
            max_wall_ms: None,
        },
        &[],
        None,
    )
    .expect("10,000-step chunk");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1e3;

    assert_eq!(outcome.steps_executed, 10_000);
    assert_eq!(outcome.stop_reason, StopReason::MaxStepsReached);
    assert_eq!(outcome.summaries.len(), 10_000);
    assert!(
        elapsed_ms < 50.0,
        "10,000 explicit steps took {elapsed_ms:.2} ms (limit < 50 ms)"
    );

    let e0 = chain.initial_energy();
    let ef = chain.total_energy();
    let rel_drift = (ef - e0).abs() / e0;
    assert!(
        rel_drift < 5e-3,
        "Symplectic energy relative drift {rel_drift:.3e} too large"
    );

    // (b) Exact `until_time` stopping (non-integer multiple of dt clamps final step).
    let mut osc = ExplicitCentralDiffStepper::new_uncoupled(
        vec![1.0],
        vec![(2.0 * std::f64::consts::PI).powi(2)],
        vec![1.0],
        vec![0.0],
    )
    .unwrap();
    let until_out = run_step_chunk(
        &mut osc,
        &ChunkConfig {
            max_steps: 10_000,
            until_time: Some(0.2537),
            dt: 0.005,
            max_wall_ms: None,
        },
        &[],
        None,
    )
    .unwrap();
    assert_eq!(until_out.stop_reason, StopReason::UntilTimeReached);
    assert!((until_out.end_time - 0.2537).abs() < 1e-13);
    assert_eq!(until_out.steps_executed, 51); // 50 * 0.005 = 0.25 + 1 clamped step of 0.0037

    // (c) Exact `StopCondition` guard triggering:
    //     (i) MaxValueExceeds on velocity
    let mut osc_guard = ExplicitCentralDiffStepper::new_uncoupled(
        vec![1.0],
        vec![16.0], // omega = 4, v_max = 4 * 1.0 = 4.0
        vec![1.0],
        vec![0.0],
    )
    .unwrap();
    let guard_out = run_step_chunk(
        &mut osc_guard,
        &ChunkConfig {
            max_steps: 5_000,
            until_time: None,
            dt: 1e-3,
            max_wall_ms: None,
        },
        &[StopCondition::MaxValueExceeds {
            field: "velocity".to_string(),
            threshold: 2.0,
        }],
        None,
    )
    .unwrap();
    match &guard_out.stop_reason {
        StopReason::GuardTriggered { name, value } => {
            assert_eq!(name, "max_value_exceeds:velocity");
            assert!(*value > 2.0 && *value < 2.05);
        }
        other => panic!("Expected GuardTriggered, got {:?}", other),
    }
    assert!(guard_out.steps_executed > 100 && guard_out.steps_executed < 200);

    //     (ii) EnergyBlowup catching deliberately unstable explicit step
    let mut osc_blowup = ExplicitCentralDiffStepper::new_uncoupled(
        vec![1.0],
        vec![100.0], // omega = 10, dt_crit = 0.2
        vec![1.0],
        vec![0.0],
    )
    .unwrap()
    .with_stability_check(false);
    let blowup_out = run_step_chunk(
        &mut osc_blowup,
        &ChunkConfig {
            max_steps: 500,
            until_time: None,
            dt: 0.25, // > dt_crit -> exponentially unstable!
            max_wall_ms: None,
        },
        &[StopCondition::EnergyBlowup { ratio_limit: 5.0 }],
        None,
    )
    .unwrap();
    match &blowup_out.stop_reason {
        StopReason::GuardTriggered { name, value } => {
            assert_eq!(name, "energy_blowup");
            assert!(*value > 5.0);
        }
        other => panic!("Expected EnergyBlowup GuardTriggered, got {:?}", other),
    }

    // (d) Cooperative `CancellationToken` mid-chunk abort via custom wrapper stepper.
    struct SelfCancellingStepper {
        inner: ExplicitCentralDiffStepper,
        token: CancellationToken,
        cancel_after_steps: usize,
    }

    impl TimeStepper for SelfCancellingStepper {
        fn current_time(&self) -> f64 {
            self.inner.current_time()
        }
        fn step_count(&self) -> usize {
            self.inner.step_count()
        }
        fn advance_one(&mut self, dt: f64) -> KernelResult<kits::time::StepMetrics> {
            let m = self.inner.advance_one(dt)?;
            if self.inner.step_count() >= self.cancel_after_steps {
                self.token.cancel();
            }
            Ok(m)
        }
        fn check_guard(&self, cond: &StopCondition) -> Option<f64> {
            self.inner.check_guard(cond)
        }
    }

    let tok = CancellationToken::new();
    let mut cancelling = SelfCancellingStepper {
        inner: ExplicitCentralDiffStepper::new_uncoupled(vec![1.0], vec![4.0], vec![1.0], vec![0.0])
            .unwrap(),
        token: tok.clone(),
        cancel_after_steps: 37,
    };
    let cancel_out = run_step_chunk(
        &mut cancelling,
        &ChunkConfig {
            max_steps: 1_000,
            until_time: None,
            dt: 1e-3,
            max_wall_ms: None,
        },
        &[],
        Some(&tok),
    )
    .unwrap();
    assert_eq!(cancel_out.stop_reason, StopReason::Cancelled);
    assert_eq!(cancel_out.steps_executed, 37);
}

// ============================================================================
// 3. DomainAdapter: FEM + Non-FEM FVM over StateBag
// ============================================================================

const SLOT_FVM_DOMAIN: &str = "fvm.domain_state";

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BoundaryPatch {
    name: String,
    patch_type: String,
    inlet_velocity: [f64; 3],
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FvmState {
    num_cells: usize,
    patches: BTreeMap<String, BoundaryPatch>,
}

impl StateArtifact for FvmState {
    fn type_tag(&self) -> &'static str {
        "fvm.state"
    }
    fn memory_bytes(&self) -> usize {
        std::mem::size_of::<Self>() + self.patches.len() * std::mem::size_of::<BoundaryPatch>()
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

struct FvmDomainAdapter;

impl DomainAdapter for FvmDomainAdapter {
    fn domain_id(&self) -> &str {
        "fvm"
    }

    fn catalog(&self, state: &StateBag) -> KernelResult<DomainCatalog> {
        let fvm = state.get::<FvmState>(SLOT_FVM_DOMAIN).ok_or_else(|| {
            DiagnosticError::new("fvm", ErrorCode::INVALID_ARGUMENT, "missing fvm.domain_state")
        })?;
        Ok(DomainCatalog {
            domain_id: "fvm".to_string(),
            summary: json!({ "num_cells": fvm.num_cells, "num_patches": fvm.patches.len() }),
            entities: fvm
                .patches
                .values()
                .map(|p| DomainEntityEntry {
                    kind: "boundary_patch".to_string(),
                    id: p.name.clone(),
                    name: p.name.clone(),
                    metadata: json!({
                        "patch_type": p.patch_type,
                        "inlet_velocity": p.inlet_velocity,
                    }),
                })
                .collect(),
        })
    }

    fn preview_mutation(
        &self,
        state: &StateBag,
        mutation: &GenericMutation,
    ) -> KernelResult<DomainMutationPreview> {
        let fvm = state.get::<FvmState>(SLOT_FVM_DOMAIN).unwrap();
        let target = mutation.target.as_deref().unwrap_or("");
        let patch = fvm.patches.get(target).ok_or_else(|| {
            DiagnosticError::new(
                "fvm",
                ErrorCode::INVALID_ARGUMENT,
                format!("Unknown patch '{target}'"),
            )
        })?;
        let vel: [f64; 3] = serde_json::from_value(mutation.params["inlet_velocity"].clone())
            .map_err(|e| {
                DiagnosticError::new("fvm", ErrorCode::INVALID_ARGUMENT, e.to_string())
            })?;
        Ok(DomainMutationPreview {
            domain_id: "fvm".to_string(),
            op: mutation.op.clone(),
            valid: vel.iter().all(|v| v.is_finite()),
            diffs: vec![MutationDiffEntry {
                field: format!("boundary_patch.{target}.inlet_velocity"),
                before: json!(patch.inlet_velocity),
                after: json!(vel),
            }],
            invalidates_topology: false,
            invalidates_pattern: false,
            warnings: Vec::new(),
            details: Value::Null,
        })
    }

    fn apply_mutation(
        &self,
        state: &StateBag,
        mutation: &GenericMutation,
    ) -> KernelResult<(StateBag, MutationDiff)> {
        let preview = self.preview_mutation(state, mutation)?;
        let fvm = state.get::<FvmState>(SLOT_FVM_DOMAIN).unwrap();
        let mut next = fvm.clone();
        let target = mutation.target.as_deref().unwrap();
        let vel: [f64; 3] =
            serde_json::from_value(mutation.params["inlet_velocity"].clone()).unwrap();
        next.patches.get_mut(target).unwrap().inlet_velocity = vel;
        let mut next_bag = state.clone();
        next_bag.insert(SLOT_FVM_DOMAIN, Arc::new(next));
        Ok((
            next_bag,
            MutationDiff {
                domain_id: "fvm".to_string(),
                op: mutation.op.clone(),
                entries: preview.diffs,
                invalidates_pattern: false,
                summary: format!("Updated FVM patch '{target}'"),
            },
        ))
    }

    fn diff_states(&self, state_a: &StateBag, state_b: &StateBag) -> KernelResult<StateDiff> {
        let a = state_a.get::<FvmState>(SLOT_FVM_DOMAIN).unwrap();
        let b = state_b.get::<FvmState>(SLOT_FVM_DOMAIN).unwrap();
        let mut entries = Vec::new();
        let mut metrics = BTreeMap::new();
        for (k, pa) in &a.patches {
            if let Some(pb) = b.patches.get(k) {
                if pa.inlet_velocity != pb.inlet_velocity {
                    entries.push(MutationDiffEntry {
                        field: format!("boundary_patch.{k}.inlet_velocity"),
                        before: json!(pa.inlet_velocity),
                        after: json!(pb.inlet_velocity),
                    });
                    metrics.insert(
                        format!("delta_vx.{k}"),
                        pb.inlet_velocity[0] - pa.inlet_velocity[0],
                    );
                }
            }
        }
        Ok(StateDiff {
            domain_id: "fvm".to_string(),
            changed_slots: if entries.is_empty() {
                vec![]
            } else {
                vec![SLOT_FVM_DOMAIN.to_string()]
            },
            entries,
            metrics,
        })
    }
}

#[test]
fn p2_3_domain_adapter_fem_and_fvm_over_state_bag() {
    let mut registry = default_domain_adapter_registry();
    registry
        .register(Arc::new(FvmDomainAdapter))
        .expect("register FVM adapter");
    assert_eq!(registry.domain_ids(), vec!["fem", "fvm"]);

    // (a) FEM adapter: catalog / preview / apply / diff / rollback with Arc<MeshIR> sharing.
    let case = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
        length: 2.0,
        nx: 4,
        ny: 2,
        e: 210_000.0,
        nu: 0.3,
        traction: 100.0,
        thickness: 1.0,
        units_tag: Some("MPa".to_string()),
    })
    .unwrap();
    let fem_bag = FemCaseArtifact::from_case(case).into_state_bag();
    let mut fem_sess = DomainTransactionSession::new(
        Arc::clone(registry.get("fem").unwrap()),
        fem_bag,
    );
    let fem_root = fem_sess.current_snapshot_id();
    let fem_cat = fem_sess.catalog().unwrap();
    assert_eq!(fem_cat.domain_id, "fem");
    assert!(fem_cat
        .entities
        .iter()
        .any(|e| e.kind == "material" && e.name == "steel"));

    let fem_mut = GenericMutation::from_fem(&ModelMutation::UpdateMaterialParam {
        target: EntitySelector::name("steel"),
        param: "E".to_string(),
        value: 260_000.0,
    })
    .unwrap();
    let fem_prev = fem_sess.preview_mutation(&fem_mut).unwrap();
    assert!(fem_prev.valid);
    assert!(!fem_prev.invalidates_pattern);

    let (fem_s1, fem_diff) = fem_sess
        .apply_mutation(&fem_mut, "raise steel E")
        .unwrap();
    assert_eq!(fem_diff.domain_id, "fem");
    let fem_sdiff = fem_sess.diff_snapshots(fem_root, fem_s1).unwrap();
    assert!((fem_sdiff.metrics["delta.material.steel.E"] - 50_000.0).abs() < 1e-9);
    // Mesh Arc preserved zero-copy across mutation!
    assert!(Arc::ptr_eq(
        fem_sess
            .state_of(fem_root)
            .unwrap()
            .get::<MeshArtifact>(SLOT_MODEL_MESH)
            .unwrap()
            .mesh(),
        fem_sess
            .state_of(fem_s1)
            .unwrap()
            .get::<MeshArtifact>(SLOT_MODEL_MESH)
            .unwrap()
            .mesh(),
    ));
    fem_sess.rollback(fem_root).unwrap();
    assert_eq!(fem_sess.current_snapshot_id(), fem_root);

    // (b) Non-FEM FVM adapter running the exact same transaction loop over StateBag!
    let mut fvm_bag = StateBag::new();
    fvm_bag.insert(
        SLOT_FVM_DOMAIN,
        Arc::new(FvmState {
            num_cells: 120_000,
            patches: BTreeMap::from([(
                "inlet".to_string(),
                BoundaryPatch {
                    name: "inlet".to_string(),
                    patch_type: "velocity_inlet".to_string(),
                    inlet_velocity: [5.0, 0.0, 0.0],
                },
            )]),
        }),
    );
    let mut fvm_sess = DomainTransactionSession::new(
        Arc::clone(registry.get("fvm").unwrap()),
        fvm_bag,
    );
    let fvm_root = fvm_sess.current_snapshot_id();
    let fvm_cat = fvm_sess.catalog().unwrap();
    assert_eq!(fvm_cat.domain_id, "fvm");
    assert_eq!(fvm_cat.entities[0].name, "inlet");

    let fvm_mut = GenericMutation::new(
        "set_inlet_velocity",
        Some("inlet".to_string()),
        json!({ "inlet_velocity": [18.5, 0.0, 0.0] }),
    );
    let fvm_prev = fvm_sess.preview_mutation(&fvm_mut).unwrap();
    assert!(fvm_prev.valid);
    let (fvm_s1, _) = fvm_sess
        .apply_mutation(&fvm_mut, "set inlet 18.5 m/s")
        .unwrap();
    let fvm_sdiff = fvm_sess.diff_snapshots(fvm_root, fvm_s1).unwrap();
    assert!((fvm_sdiff.metrics["delta_vx.inlet"] - 13.5).abs() < 1e-12);
    fvm_sess.rollback(fvm_root).unwrap();
    assert_eq!(
        fvm_sess
            .current_state()
            .get::<FvmState>(SLOT_FVM_DOMAIN)
            .unwrap()
            .patches["inlet"]
            .inlet_velocity[0],
        5.0
    );

    // Ensure `FemDomainAdapter` also works standalone without `DomainTransactionSession`.
    let standalone = FemDomainAdapter::new();
    assert_eq!(standalone.domain_id(), "fem");
}

// ============================================================================
// 4. Versioned C-ABI Constitutive Plugin End-to-End through FemAssembler + SOL 101
// ============================================================================

const C_ABI_E: f64 = 210_000.0;
const C_ABI_NU: f64 = 0.3;

/// Pure `extern "C"` isotropic linear elastic batch constitutive plugin matching
/// `Elastic::try_new(210_000.0, 0.3)` across PlaneStress, PlaneStrain, and Solid3D.
unsafe extern "C" fn c_abi_elastic_eval_batch(args_ptr: *const ConstitutiveBatchAbiArgs) -> i32 {
    if args_ptr.is_null() {
        return ABI_ERR_INVALID_ARGS;
    }
    let args = &*args_ptr;
    if args.num_points == 0 {
        return ABI_OK;
    }
    if args.strains_ptr.is_null() || args.stresses_out_ptr.is_null() {
        return ABI_ERR_INVALID_ARGS;
    }

    let e = C_ABI_E;
    let nu = C_ABI_NU;
    let g = e / (2.0 * (1.0 + nu));
    let lam = e * nu / ((1.0 + nu) * (1.0 - 2.0 * nu));
    let mut d = [0.0_f64; 36];

    match args.analysis_mode {
        ABI_MODE_PLANE_STRESS => {
            let c = e / (1.0 - nu * nu);
            d[0] = c;
            d[1] = c * nu;
            d[6] = c * nu;
            d[7] = c;
            d[21] = g;
        }
        ABI_MODE_PLANE_STRAIN => {
            let c11 = lam + 2.0 * g;
            d[0] = c11;
            d[1] = lam;
            d[6] = lam;
            d[7] = c11;
            d[12] = lam;
            d[13] = lam;
            d[21] = g;
        }
        ABI_MODE_SOLID_3D => {
            let c11 = lam + 2.0 * g;
            d[0] = c11;
            d[1] = lam;
            d[2] = lam;
            d[6] = lam;
            d[7] = c11;
            d[8] = lam;
            d[12] = lam;
            d[13] = lam;
            d[14] = c11;
            d[21] = g;
            d[28] = g;
            d[35] = g;
        }
        _ => return ABI_ERR_UNSUPPORTED_MODE,
    }

    let strains = std::slice::from_raw_parts(args.strains_ptr, args.num_points * 6);
    let stresses = std::slice::from_raw_parts_mut(args.stresses_out_ptr, args.num_points * 6);
    let mut tangents = if !args.tangents_out_ptr.is_null() {
        Some(std::slice::from_raw_parts_mut(
            args.tangents_out_ptr,
            args.num_points * 36,
        ))
    } else {
        None
    };

    for pt in 0..args.num_points {
        let ep = &strains[pt * 6..(pt + 1) * 6];
        let sp = &mut stresses[pt * 6..(pt + 1) * 6];
        for i in 0..6 {
            let mut sum = 0.0;
            for j in 0..6 {
                sum += d[6 * i + j] * ep[j];
            }
            sp[i] = sum;
        }
        if let Some(ref mut t_all) = tangents {
            t_all[pt * 36..(pt + 1) * 36].copy_from_slice(&d);
        }
    }

    ABI_OK
}

/// Faulty C-ABI plugin writing NaN into stresses (must be rejected fail-closed by adapter).
unsafe extern "C" fn c_abi_nan_plugin(args_ptr: *const ConstitutiveBatchAbiArgs) -> i32 {
    let args = &*args_ptr;
    let stresses = std::slice::from_raw_parts_mut(args.stresses_out_ptr, args.num_points * 6);
    stresses[0] = f64::NAN;
    ABI_OK
}

fn solve_sol101_with_model(
    case: &fem_ir::CaseIR,
    model: Arc<dyn ConstitutiveModel>,
) -> Vec<f64> {
    let mut assembler = FemAssembler::new(FemAssemblyConfig {
        storage: MatrixStorage::SymmetricLower,
        deterministic: true,
        subcase_id: 1,
    });
    for &mat_id in case.materials.keys() {
        assembler.register_material(mat_id, Arc::clone(&model));
    }

    let physical = assembler
        .assemble_linear_subcase(case, 1, VersionChain::new())
        .expect("assemble physical system");
    let cset = case.constraint_sets.get(&1).expect("constraint set 1");
    let spc_pass = Arc::new(
        SpcEliminationPass::try_new(
            fem_ir::extract_spc_prescribed(cset, &physical.dof_layout).expect("extract spc"),
        )
        .expect("spc pass"),
    );

    let (reduced, undo_tok) = spc_pass
        .forward(physical.into_initial_reduced())
        .expect("forward spc pass");
    let mut stack = RecoveryStack::new();
    stack.push(spc_pass, undo_tok);

    let solver = FaerLltSolver::new(FaerLltConfig::default()).expect("create FaerLltSolver");
    use kits::algebra::LinearSolver;
    let sym = solver
        .analyze(&reduced.matrix.pattern(), reduced.versions.pattern)
        .expect("analyze");
    let num = solver
        .factorize(sym.as_ref(), &reduced.matrix, reduced.versions.numeric)
        .expect("factorize");
    let mut u_red = vec![0.0; reduced.rhs.len()];
    num.solve(&reduced.rhs, &mut u_red).expect("solve");

    let sol = fem_ir::SystemSolution {
        u: u_red,
        lambda_support: None,
        lambda_mpc: None,
        versions: reduced.versions,
        subcase_id: reduced.subcase_id,
    };
    stack.recover(sol).expect("recover full displacement").u
}

#[test]
fn p2_4_c_abi_constitutive_plugin_end_to_end_sol101_and_version_rejection() {
    // (a) Valid C-ABI header + registration in PluginRegistry.
    let header = PluginAbiHeader::from_static(
        "material",
        "mat.c_abi_elastic_v1",
        ABI_FLAG_DETERMINISTIC | ABI_FLAG_THREAD_SAFE | ABI_FLAG_SYMMETRIC_TANGENT,
    );
    let (slot, plugin_id) = validate_abi_header(&header).expect("validate C-ABI header");
    assert_eq!(slot, "material");
    assert_eq!(plugin_id, "mat.c_abi_elastic_v1");

    let c_abi_model = Arc::new(
        CAbiConstitutiveAdapter::try_new(
            &header,
            c_abi_elastic_eval_batch,
            MaterialStateLayout::stateless(),
        )
        .expect("create CAbiConstitutiveAdapter"),
    );

    let mut reg = PluginRegistry::new();
    reg.register(c_abi_model.descriptor())
        .expect("register C-ABI material plugin");
    assert!(reg.get("mat.c_abi_elastic_v1").is_some());

    // (b) End-to-end SOL 101 comparison: C-ABI plugin vs native Rust `Elastic` (< 1e-14).
    let case = build_builtin_case(&BuiltinModelSpec::UniaxialQuad4 {
        length: 2.0,
        nx: 4,
        ny: 4,
        e: C_ABI_E,
        nu: C_ABI_NU,
        traction: 150.0,
        thickness: 1.0,
        units_tag: Some("MPa".to_string()),
    })
    .expect("build quad4 case");

    let native_model: Arc<dyn ConstitutiveModel> =
        Arc::new(Elastic::try_new(C_ABI_E, C_ABI_NU).unwrap());

    let u_native = solve_sol101_with_model(&case, native_model);
    let u_c_abi = solve_sol101_with_model(&case, c_abi_model as Arc<dyn ConstitutiveModel>);

    assert_eq!(u_native.len(), u_c_abi.len());
    let max_diff = u_native
        .iter()
        .zip(u_c_abi.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-14,
        "SOL 101 C-ABI vs native Elastic max displacement diff = {max_diff:.3e} >= 1e-14"
    );

    // (c) ABI version mismatch MUST be rejected cleanly!
    let mut wrong_ver_header = PluginAbiHeader::from_static("material", "mat.future_v99", 0);
    wrong_ver_header.abi_version = RUSTULATION_C_ABI_VERSION + 98;
    let ver_err = CAbiConstitutiveAdapter::try_new(
        &wrong_ver_header,
        c_abi_elastic_eval_batch,
        MaterialStateLayout::stateless(),
    )
    .unwrap_err();
    assert_eq!(ver_err.code.as_str(), ErrorCode::PROTOCOL_VERSION_MISMATCH);

    // (d) Faulty C-ABI plugin writing NaN MUST be rejected fail-closed!
    let nan_header = PluginAbiHeader::from_static("material", "mat.c_abi_nan", 0);
    let nan_adapter = CAbiConstitutiveAdapter::try_new(
        &nan_header,
        c_abi_nan_plugin,
        MaterialStateLayout::stateless(),
    )
    .unwrap();
    let strains = [EngineeringStrain::from_components(1e-3, 0.0, 0.0, 0.0, 0.0, 0.0)];
    let mut stresses = [Stress::ZERO];
    let nan_err = nan_adapter
        .evaluate_batch(
            &ConstitutiveBatchInput {
                mode: AnalysisMode::PlaneStress { thickness: 1.0 },
                strains: &strains,
                committed_state: None,
            },
            &mut ConstitutiveBatchOutput {
                stresses: &mut stresses,
                tangents: None,
                trial_state: None,
            },
        )
        .unwrap_err();
    assert_eq!(
        nan_err.code.as_str(),
        DomainErrorCode::NonFiniteValue.as_str()
    );
}
