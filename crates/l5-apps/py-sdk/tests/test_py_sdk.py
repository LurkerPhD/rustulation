"""Comprehensive M3 + M5 + M6 pytest verification suite for `crates/py-sdk`."""

from __future__ import annotations

import gc
import inspect
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

import rustulation as rsl
from rustulation import (
    CapabilityMismatchError,
    EvaluationContextMismatchError,
    ExecutionTier,
    FieldBuffer,
    NonPortableWorkflowError,
    Session,
    UnsupportedAlterCardError,
    _native,
    ops,
    trace_workflow,
)
from rustulation._native import (
    export_bdf,
    export_inp,
    import_bdf,
    import_inp_str,
    replay_portable_workflow,
)
from rustulation.sol_101 import run_sol_101
from rustulation.sol_106 import run_sol_106

REPO_ROOT = Path(__file__).resolve().parents[4]
GOLDEN_DIR = REPO_ROOT / "crates" / "benchmarks" / "golden"
CANTILEVER_BDF = GOLDEN_DIR / "solid_cantilever_cord2r_rbe2" / "model.bdf"
ALTER_BDF = GOLDEN_DIR / "alter_rejected" / "model.bdf"


# ---------------------------------------------------------------------------
# 1. Read-only zero-copy NumPy view & controlled CoW (`FieldBuffer`)
# ---------------------------------------------------------------------------


def test_field_buffer_zero_copy_readonly_and_cow():
    buf = FieldBuffer("disp_1d", [1.0, 2.5, -3.75, 4.0], location="Node", units="m")
    assert buf.version() == 1
    assert buf.shape() == [4]

    arr = buf.as_numpy()
    assert isinstance(arr, np.ndarray)
    assert arr.shape == (4,)
    assert arr.dtype == np.float64

    # Zero-copy pointer equality against Rust Arc<[f64]> backing address
    ptr = buf.data_ptr()
    assert arr.ctypes.data == ptr
    assert arr.__array_interface__["data"][0] == ptr
    assert arr.flags.writeable is False
    assert arr.flags.owndata is False

    # Direct mutation MUST raise ValueError
    with pytest.raises(ValueError, match="read-only"):
        arr[0] = 99.0

    # Attempting to flip writeable flag MUST raise ValueError (OWNDATA=False)
    with pytest.raises(ValueError):
        arr.flags.writeable = True

    # Controlled CoW update bumps version and allocates a new Arc, leaving `arr` untouched
    buf_v2 = buf.with_updated_values([10.0, 20.0, 30.0, 40.0])
    assert buf_v2.version() == 2
    assert buf.version() == 1
    assert buf_v2.data_ptr() != ptr

    arr_v2 = buf_v2.as_numpy()
    assert arr_v2.ctypes.data == buf_v2.data_ptr()
    assert np.allclose(arr_v2, [10.0, 20.0, 30.0, 40.0])
    assert np.allclose(arr, [1.0, 2.5, -3.75, 4.0])

    # Dropping the original Python FieldBuffer holder MUST keep `arr` valid via ArcF64Owner
    del buf
    gc.collect()
    assert np.allclose(arr, [1.0, 2.5, -3.75, 4.0])

    # Also verify 2D tensor view preserves zero-copy pointer and read-only enforcement
    buf_2d = FieldBuffer("stress_2d", [1.0, 2.0, 3.0, 4.0, 5.0, 6.0], shape=[1, 6])
    arr_2d = buf_2d.as_numpy()
    assert arr_2d.shape == (1, 6)
    assert arr_2d.ctypes.data == buf_2d.data_ptr()
    assert arr_2d.flags.writeable is False
    with pytest.raises(ValueError):
        arr_2d[0, 0] = 99.0
    with pytest.raises(ValueError):
        arr_2d.flags.writeable = True


# ---------------------------------------------------------------------------
# 2. Deck import/export & hard NASTRAN `ALTER` rejection
# ---------------------------------------------------------------------------


def test_deck_import_export_and_hard_alter_rejection(tmp_path: Path):
    case, rep = import_bdf(str(CANTILEVER_BDF), units_tag="N-mm")
    assert case.num_nodes == 13
    assert case.num_elements == 2
    assert rep.exact_count > 0
    assert rep.ignored_non_physical_count > 0  # TITLE, ECHO, PLOTEL, etc.
    rep_dict = rep.to_dict()
    assert "items" in rep_dict and "mesh_quality" in rep_dict

    # Export to BDF and INP and re-import INP cleanly
    bdf_out = tmp_path / "exported.bdf"
    bdf_text, bdf_rep = export_bdf(case, str(bdf_out))
    assert bdf_out.is_file()
    assert "CHEXA" in bdf_text
    assert bdf_rep.item_count > 0

    inp_out = tmp_path / "exported.inp"
    inp_text, inp_rep = export_inp(case, str(inp_out))
    assert inp_out.is_file()
    assert "*NODE" in inp_text
    assert inp_rep.item_count > 0

    case_from_inp, inp_import_rep = import_inp_str(inp_text)
    assert case_from_inp.num_nodes == case.num_nodes
    assert case_from_inp.num_elements == case.num_elements
    assert inp_import_rep.item_count > 0

    # Hard NASTRAN ALTER error propagation (never silently ignored!)
    with pytest.raises(UnsupportedAlterCardError) as exc_info:
        import_bdf(str(ALTER_BDF))
    assert "UNSUPPORTED_ALTER_CARD" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 3. White-box `sol_101` Eager on real `.bdf` (smoothing toggle, lagrange+faer_lu,
#    capability mismatch, and custom Python NumPy post-processing before VTU export)
# ---------------------------------------------------------------------------


def test_whitebox_sol101_eager_on_real_bdf(tmp_path: Path):
    # (a) Default Elimination + faer_llt WITH nodal smoothing on real multi-subcase BDF
    session = Session.from_bdf(str(CANTILEVER_BDF), units_tag="N-mm")
    out_smoothed = run_sol_101(session, smooth_stress=True, smoothing_method="average")
    assert set(out_smoothed.result.subcase_ids) == {10, 20}
    assert 10 in out_smoothed.smoothed_stresses and len(out_smoothed.smoothed_stresses[10]) >= 1

    sc10_elim = out_smoothed.result.subcase(10)
    assert out_smoothed.equilibrium[10]["force_error"] < 1e-10
    assert out_smoothed.equilibrium[10]["moment_error"] < 1e-10
    u_elim = sc10_elim.displacement().as_numpy()
    assert u_elim.flags.writeable is False
    assert u_elim.shape == (13, 3)

    # (b) Skip nodal smoothing cleanly (smooth_stress=False)
    out_raw = run_sol_101(session, subcases=[10], smooth_stress=False)
    assert out_raw.smoothed_stresses == {}
    assert out_raw.result.subcase(10).smoothed_stress_by_property() == {}

    # (c) Swap constraint="lagrange" + solver="faer_lu" and match Elimination solution!
    # Also verify capability negotiation rejects lagrange + faer_llt!
    session_lag = Session.from_bdf(str(CANTILEVER_BDF), units_tag="N-mm")
    with pytest.raises(CapabilityMismatchError):
        run_sol_101(session_lag, subcases=[10], constraint="lagrange", solver="faer_llt")

    out_lag = run_sol_101(
        session_lag,
        subcases=[10],
        constraint="lagrange",
        solver="faer_lu",
        smooth_stress=False,
    )
    sc10_lag = out_lag.result.subcase(10)
    u_lag = sc10_lag.displacement().as_numpy()
    assert np.allclose(u_lag, u_elim, rtol=1e-9, atol=1e-11)
    assert out_lag.equilibrium[10]["force_error"] < 1e-10

    # Also verify constraint="penalty" + Krylov PCG solver swap on a builtin uniaxial model
    s_pen = Session.from_builtin_uniaxial(length=1.0, nx=2, ny=2, e=1000.0, nu=0.3, traction=10.0)
    out_pen = run_sol_101(
        s_pen,
        constraint="penalty",
        penalty_alpha=1e9,
        solver="pcg",
        precond="jacobi",
        tol=1e-11,
        smooth_stress=False,
    )
    assert out_pen.result.first_subcase().max_displacement == pytest.approx(
        float(np.hypot(0.01, -0.003)), rel=1e-4
    )

    # (d) Insert a custom Python NumPy post-processing operator in Eager mode before VTU export
    yield_strength = 250.0

    def compute_safety_factor(subcase_res):
        vm_buf = subcase_res.von_mises_elem()
        vm_np = vm_buf.as_numpy()
        assert vm_np.flags.writeable is False
        sf_vals = yield_strength / np.maximum(vm_np, 1e-12)
        return FieldBuffer(
            "safety_factor",
            sf_vals,
            shape=[len(sf_vals)],
            location="ElementCenter",
            units="1",
        )

    vtu_dir = tmp_path / "sol101_vtu"
    out_custom = run_sol_101(
        session,
        subcases=[10],
        smooth_stress=True,
        post_ops=[compute_safety_factor],
        export_vtu_dir=vtu_dir,
    )
    assert 10 in out_custom.custom_fields
    sf_buf = out_custom.custom_fields[10][0]
    assert sf_buf.name == "safety_factor"
    sf_arr = sf_buf.as_numpy()
    assert np.all(sf_arr > 0.0)
    assert out_custom.vtu_export is not None
    assert "safety_factor" in out_custom.vtu_export["extra_field_names"]
    pvd_path = Path(out_custom.vtu_export["pvd_path"])
    assert pvd_path.is_file()
    vtu_files = [Path(p) for p in out_custom.vtu_export["vtu_files"]]
    assert len(vtu_files) == 1 and vtu_files[0].is_file()
    vtu_xml = vtu_files[0].read_text(encoding="utf-8")
    assert 'Name="safety_factor"' in vtu_xml


# ---------------------------------------------------------------------------
# 4. White-box `sol_106` Eager (`DruckerPrager` loading-unloading, composite & single-step)
# ---------------------------------------------------------------------------


def test_whitebox_sol106_drucker_prager_composite_and_single_step():
    # Plane-strain uniaxial compression beyond Drucker-Prager yield, then full unloading to 0
    # E=10000, nu=0.3, c=20, phi=30 deg, psi=30 deg, H=500, compressive traction=-150
    session = Session.from_builtin_drucker_prager(
        length=1.0,
        nx=2,
        ny=2,
        e=10000.0,
        nu=0.3,
        cohesion=20.0,
        phi_deg=30.0,
        psi_deg=30.0,
        hardening=500.0,
        traction=-150.0,
        plane_strain=True,
    )

    # (a) Unified SOL 106 (Newton + LineSearch + Adaptive Cutback) loading [1.0] -> unloading [0.0]
    comp = run_sol_106(
        session,
        load_targets=[1.0, 0.0],
        method="full_newton",
        solver="faer_lu",
        line_search=True,
        initial_step_size=0.25,
    )
    assert abs(comp.final_load_factor) < 1e-12
    assert comp.max_kappa > 1e-4, "Specimen must yield plastically under compressive load"
    assert comp.max_displacement > 1e-4, "Permanent plastic displacement must remain after unloading"

    # Plane-strain stress at peak (lambda == 1.0) must have non-zero sigma_zz (component index 2)
    incs = comp.increments()
    peak_inc = max(incs, key=lambda r: r["load_factor"])
    assert abs(peak_inc["load_factor"] - 1.0) < 1e-12
    assert abs(peak_inc["mean_stress"][0] - (-150.0)) < 1e-4
    assert abs(peak_inc["mean_stress"][2]) > 1.0, "Plane strain must produce real out-of-plane sigma_33"

    # After full unloading to lambda=0, mean stress returns near zero while kappa stays locked
    assert abs(comp.mean_stress()[0]) < 1e-4
    assert comp.equilibrium()["force_error"] < 1e-9

    # Zero-copy read-only NumPy check on SOL 106 fields
    kappa_buf = comp.kappa_gp()
    kappa_np = kappa_buf.as_numpy()
    assert kappa_np.ctypes.data == kappa_buf.data_ptr()
    assert kappa_np.flags.writeable is False
    assert np.all(kappa_np > 1e-4)

    # (b) White-box single-step mode driving Sol106Stepper with a Python callback hook
    observed_lambdas: list[float] = []

    def step_hook(step_info, stepper):
        observed_lambdas.append(float(step_info["load_factor"]))
        assert stepper.step_id == step_info["step_id"]

    step_out = run_sol_106(
        session,
        load_targets=[1.0, 0.0],
        method="full_newton",
        solver="faer_lu",
        line_search=True,
        initial_step_size=0.25,
        on_step_converged=step_hook,
    )
    assert len(observed_lambdas) == len(step_out.increments)
    assert abs(step_out.final_load_factor) < 1e-12
    assert np.isclose(step_out.stepper.max_kappa, comp.max_kappa, rtol=1e-4)
    assert np.allclose(
        step_out.displacement().as_numpy(),
        comp.displacement().as_numpy(),
        rtol=1e-4,
        atol=1e-8,
    )

    # (c) Interactive single-iteration stepping + M5 atomic state transaction (abort leaves committed untouched!)
    stepper = session.create_sol106_stepper(method="full_newton", solver="faer_lu")
    res_half = stepper.step_increment(0.5, commit=True)
    assert res_half["converged"] is True
    snap_branch = stepper.clone_state()

    stepper.begin_increment(1.0)
    it1 = stepper.step_iteration()
    assert it1["status"] in ("continue", "converged")
    stepper.abort_current_increment()
    # Aborting must leave committed state completely unchanged at lambda=0.5!
    assert stepper.current_load_factor == pytest.approx(0.5)
    assert np.allclose(
        stepper.displacement().as_numpy(),
        snap_branch.displacement().as_numpy(),
    )


# ---------------------------------------------------------------------------
# 5. `Session` control-plane lifecycle + `evaluate_target` context-mismatch rejection
# ---------------------------------------------------------------------------


def test_session_control_plane_and_target_context_rejection():
    session = Session.from_builtin_uniaxial(
        length=1.0, nx=2, ny=2, e=1000.0, nu=0.3, traction=10.0, thickness=1.0, units_tag="SI"
    )
    snap0 = session.current_snapshot_id()

    # Catalog & Unicode business alias registration
    cat = session.catalog()
    assert cat["model_name"] == "uniaxial_quad4"
    assert len(cat["materials"]) == 1
    mat_name = cat["materials"][0]["name"]
    session.register_alias("material", mat_name, "主结构钢材")
    assert "主结构钢材" in session.catalog()["materials"][0]["aliases"]

    # Solve baseline snapshot
    sol0 = session.solve_sol101()
    u0 = sol0.first_subcase().max_displacement
    assert u0 > 0.0

    # Preview mutation (dry run does not change snapshot ID)
    mutation = {
        "op": "update_material_param",
        "target": {"by": "name", "value": "主结构钢材"},
        "param": "E",
        "value": 2000.0,
    }
    preview = session.preview_mutation(mutation)
    assert preview["valid"] is True
    assert preview["invalidates_sparsity_pattern"] is False
    assert session.current_snapshot_id() == snap0

    # Apply mutation transactionally -> commits new snapshot
    snap1, applied_preview = session.apply_mutation(mutation, message="double Young modulus")
    assert snap1 != snap0
    assert applied_preview["valid"] is True
    sol1 = session.solve_sol101()
    u1 = sol1.first_subcase().max_displacement
    assert u1 == pytest.approx(0.5 * u0, rel=1e-10)

    # Diff snapshots
    diff = session.diff_snapshots(snap0, snap1, subcase_id=1)
    assert diff["delta_max_displacement"] < 0.0
    assert diff["field_l2_deltas"]["displacement"] > 0.0

    # Rollback to snap0 and confirm state restored
    session.rollback(snap0)
    assert session.current_snapshot_id() == snap0
    snaps = session.snapshot_list()
    assert len(snaps) >= 2
    assert any(s["id"] == snap0 and s["is_current"] for s in snaps)

    # Fork + batch_evaluate parallel parameter sweep
    fork_id = session.fork(snap0, "sweep_branch", "fork before sweep")
    assert fork_id != snap0
    candidates = [
        {
            "label": "E_500",
            "mutations": [
                {
                    "op": "update_material_param",
                    "target": {"by": "name", "value": mat_name},
                    "param": "E",
                    "value": 500.0,
                }
            ],
        },
        {
            "label": "E_2000",
            "mutations": [
                {
                    "op": "update_material_param",
                    "target": {"by": "name", "value": mat_name},
                    "param": "E",
                    "value": 2000.0,
                }
            ],
        },
    ]
    trial_table = session.batch_evaluate(snap0, candidates, max_threads=2)
    assert len(trial_table["rows"]) == 2
    assert all(r["status"] == "succeeded" for r in trial_table["rows"])
    u_500 = trial_table["rows"][0]["max_displacement"]
    u_2000 = trial_table["rows"][1]["max_displacement"]
    assert u_500 == pytest.approx(4.0 * u_2000, rel=1e-10)

    # Full-context evaluate_target: passes on exact context, rejects any mismatch!
    session.rollback(snap0)
    session.solve_sol101()
    # Right-edge node external ID 3 is at (x=1, y=0): u_x = t*L/E = 10/1000 = 0.01, u_y = 0
    valid_target = {
        "name": "uniaxial_exact",
        "quantities": [
            {
                "quantity_name": "displacement",
                "context": {
                    "units_tag": "SI",
                    "coord_frame": "Global",
                    "subcase_id": 1,
                    "step_id": 0,
                    "location": "Node",
                    "component_order": ["Tx", "Ty", "Tz"],
                    "smoothing_mode": "raw",
                    "property_group": None,
                },
                "tolerance": {
                    "abs_tol": 1e-10,
                    "rel_tol": 1e-9,
                    "ref_floor": 1e-8,
                    "tier": "L1",
                },
                "samples": [
                    {"external_id": 3, "gp_index": None, "values": [0.01, 0.0, 0.0]},
                ],
                "top_k": 3,
            }
        ],
    }
    eval_ok = session.evaluate_target(valid_target, subcase_id=1)
    assert eval_ok["passed"] is True

    # Mismatched units_tag MUST be rejected with EvaluationContextMismatchError!
    bad_target = json.loads(json.dumps(valid_target))
    bad_target["quantities"][0]["context"]["units_tag"] = "mm-MPa"
    with pytest.raises(EvaluationContextMismatchError) as exc_info:
        session.evaluate_target(bad_target, subcase_id=1)
    assert "EVALUATION_CONTEXT_MISMATCH" in str(exc_info.value)


# ---------------------------------------------------------------------------
# 6. `Traceable` & `Portable` freeze + pure-Rust CLI replay without Python
#    + exact node_id & source_location rejection for Python callbacks & dynamic branches
# ---------------------------------------------------------------------------


def test_traceable_portable_freeze_pure_rust_cli_replay_and_callback_rejection(tmp_path: Path):
    workflow_path = tmp_path / "portable_workflow.json"
    vtu_dir = tmp_path / "portable_vtu"

    # (a) Trace a pure-Rust workflow and freeze to workflow.json
    with trace_workflow("portable_uniaxial_sol101", tier=ExecutionTier.TRACEABLE) as wf:
        model = ops.build_builtin_model(
            length=1.0,
            nx=2,
            ny=2,
            e=1000.0,
            nu=0.3,
            traction=10.0,
            thickness=1.0,
            units_tag="SI",
            node_id="build_model",
        )
        mutated = ops.apply_mutation(
            model,
            {
                "op": "scale_load",
                "target": {"by": "external_id", "value": 1},
                "factor": 2.0,
            },
            message="double traction to 20",
            node_id="scale_load_2x",
        )
        solved = run_sol_101(
            mutated,
            constraint="elimination",
            solver="faer_llt",
            export_vtu_dir=vtu_dir,
        )
        assert solved is not None

    val_report = wf.validate()
    assert val_report["portable_ready"] is True

    frozen_json = wf.freeze(workflow_path)
    assert workflow_path.is_file()
    frozen_obj = json.loads(frozen_json)
    assert frozen_obj["tier"] == "portable"

    # Replay via in-process pure-Rust PortableExecutor
    replay_inproc = replay_portable_workflow(str(workflow_path))
    assert replay_inproc["workflow_name"] == "portable_uniaxial_sol101"
    assert len(replay_inproc["subcases"]) == 1
    # Scaled traction = 20, E = 1000, L = 1, nu = 0.3 -> max|u| at top-right = sqrt(0.02^2 + (-0.006)^2)
    expected_max_u = float(np.hypot(0.02, -0.006))
    assert replay_inproc["subcases"][0]["max_displacement"] == pytest.approx(expected_max_u, rel=1e-9)

    # Replay via standalone pure-Rust `rustulation` CLI binary completely WITHOUT Python!
    proc = subprocess.run(
        ["cargo", "run", "--quiet", "--bin", "rustulation", "--", "run", str(workflow_path), "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    cli_out = json.loads(proc.stdout)
    assert cli_out["workflow"] == "portable_uniaxial_sol101"
    assert cli_out["subcases"][0]["max_displacement"] == pytest.approx(expected_max_u, rel=1e-9)
    assert cli_out["subcases"][0]["equilibrium_force_error"] < 1e-11
    assert (vtu_dir / "results.pvd").is_file()

    # (b) Freezing a workflow containing a Python callback MUST fail with exact node_id & source_location!
    def my_non_portable_numpy_hook(res):
        return res

    with trace_workflow("workflow_with_py_callback", tier=ExecutionTier.TRACEABLE) as bad_wf:
        m = ops.build_builtin_model(node_id="init_model")
        s = ops.solve_sol101(m, node_id="solve_step")
        expected_line = inspect.currentframe().f_lineno + 1
        ops.python_op(my_non_portable_numpy_hook, s, node_id="custom_py_post_node")

    with pytest.raises(NonPortableWorkflowError) as cb_exc:
        bad_wf.freeze()
    err_msg = str(cb_exc.value)
    assert "NON_PORTABLE_WORKFLOW" in err_msg
    assert "custom_py_post_node" in err_msg
    assert "my_non_portable_numpy_hook" in err_msg
    assert Path(__file__).name in err_msg
    assert str(expected_line) in err_msg

    # Also confirm white-box run_sol_101(..., post_ops=[...]) under tracing rejects freeze with source location
    with trace_workflow("sol101_with_post_op", tier=ExecutionTier.TRACEABLE) as post_wf:
        m2 = ops.build_builtin_model(node_id="init_post")
        post_line = inspect.currentframe().f_lineno + 1
        run_sol_101(m2, post_ops=[my_non_portable_numpy_hook])
    with pytest.raises(NonPortableWorkflowError) as post_exc:
        post_wf.freeze()
    post_msg = str(post_exc.value)
    assert "NON_PORTABLE_WORKFLOW" in post_msg
    assert "my_non_portable_numpy_hook" in post_msg
    assert Path(__file__).name in post_msg
    assert str(post_line) in post_msg

    # (c) Data-dependent Python control flow (`if traced > 0:`) in Traceable mode MUST fail
    #     immediately with exact node_id & source_location!
    with trace_workflow("workflow_with_dynamic_branch", tier=ExecutionTier.TRACEABLE) as dyn_wf:
        m = ops.build_builtin_model(node_id="init_dyn")
        s = ops.solve_sol101(m, node_id="solve_dyn")
        branch_line = inspect.currentframe().f_lineno + 2
        with pytest.raises(NonPortableWorkflowError) as dyn_exc:
            if s > 0.0:  # pragma: no cover
                pass
    dyn_msg = str(dyn_exc.value)
    assert "NON_TRACEABLE_WORKFLOW" in dyn_msg
    assert Path(__file__).name in dyn_msg
    assert str(branch_line) in dyn_msg
    assert any(n["op_id"] == "python.dynamic_control_flow" for n in dyn_wf.nodes)


# ---------------------------------------------------------------------------
# 7. Local SQLite session persistence, auto-logging, FTS5 search & reload
# ---------------------------------------------------------------------------


def test_sqlite_session_persistence_search_and_reload(tmp_path: Path):
    db_path = tmp_path / "rustulation_sessions.db"

    # Session 1: attach SQLite, run mutations/solves/evaluations/interactions, then drop it.
    s1 = Session.from_builtin_uniaxial(
        length=1.0, nx=2, ny=2, e=1000.0, nu=0.3, traction=10.0, thickness=1.0, units_tag="SI"
    )
    sid1 = s1.attach_sqlite(str(db_path))
    assert sid1 == s1.session_id
    assert db_path.is_file()

    snap0 = s1.current_snapshot_id()
    mat_name = s1.catalog()["materials"][0]["name"]

    row_id = s1.record_interaction(
        "engineer",
        "hypothesis",
        "Doubling spar flange modulus reduces tip deflection by half",
        payload={"material": mat_name, "expected_ratio": 0.5, "tag": "calibr_alpha"},
    )
    assert row_id > 0

    s1.solve_sol101()
    valid_target = {
        "name": "uniaxial_sqlite_target",
        "quantities": [
            {
                "quantity_name": "displacement",
                "context": {
                    "units_tag": "SI",
                    "coord_frame": "Global",
                    "subcase_id": 1,
                    "step_id": 0,
                    "location": "Node",
                    "component_order": ["Tx", "Ty", "Tz"],
                    "smoothing_mode": "raw",
                    "property_group": None,
                },
                "tolerance": {
                    "abs_tol": 1e-10,
                    "rel_tol": 1e-9,
                    "ref_floor": 1e-8,
                    "tier": "L1",
                },
                "samples": [
                    {"external_id": 3, "gp_index": None, "values": [0.01, 0.0, 0.0]},
                ],
                "top_k": 3,
            }
        ],
    }
    eval_ok = s1.evaluate_target(valid_target, subcase_id=1)
    assert eval_ok["passed"] is True

    snap_cp = s1.snapshot("pre-mutation checkpoint")
    assert snap_cp != snap0

    mutation = {
        "op": "update_material_param",
        "target": {"by": "name", "value": mat_name},
        "param": "E",
        "value": 2000.0,
    }
    snap1, preview = s1.apply_mutation(mutation, message="double Young modulus to 2000")
    assert preview["valid"] is True
    assert snap1 != snap_cp

    s1.fork(snap0, "alt_sweep", "branch for parameter sweep")
    s1.rollback(snap0)

    # Query current session history (all & filtered by kind)
    all_hist = s1.query_history()
    kinds = [h["kind"] for h in all_hist]
    for expected in (
        "session_created",
        "hypothesis",
        "solve_sol101",
        "evaluate_target",
        "snapshot",
        "apply_mutation",
        "fork",
        "rollback",
    ):
        assert expected in kinds, f"Expected kind {expected!r} in {kinds}"

    hyp_only = s1.query_history(kind="hypothesis")
    assert len(hyp_only) == 1
    assert hyp_only[0]["actor"] == "engineer"
    assert hyp_only[0]["payload"]["tag"] == "calibr_alpha"

    # FTS5 search matches both summary and JSON payload
    hits_summary = s1.search_history("flange")
    assert len(hits_summary) == 1
    assert hits_summary[0]["kind"] == "hypothesis"
    hits_payload = s1.search_history("calibr_alpha")
    assert len(hits_payload) == 1
    assert hits_payload[0]["session_id"] == sid1

    # Drop session 1 completely and reload SQLite in a brand new Session 2!
    del s1
    gc.collect()

    s2 = Session.from_builtin_uniaxial(
        length=1.0, nx=2, ny=2, e=1000.0, nu=0.3, traction=10.0, thickness=1.0, units_tag="SI"
    )
    sid2 = s2.attach_sqlite(str(db_path))
    assert sid2 != sid1

    # Verify both sessions exist in DB across reload
    sessions = s2.list_sessions()
    session_ids = [s["session_id"] for s in sessions]
    assert sid1 in session_ids and sid2 in session_ids

    # FTS5 search from session 2 finds session 1's interactions across reload!
    reloaded_hits = s2.search_history("flange")
    assert len(reloaded_hits) == 1
    assert reloaded_hits[0]["session_id"] == sid1
    assert reloaded_hits[0]["payload"]["expected_ratio"] == pytest.approx(0.5)

    # Full structured tables from session 1 remain queryable from session 2!
    s1_hist = s2.query_history(session_id=sid1)
    assert len(s1_hist) == len(all_hist)
    s1_muts = s2.query_mutations(session_id=sid1)
    assert len(s1_muts) == 1
    s1_snaps = s2.query_snapshots(session_id=sid1)
    assert len(s1_snaps) >= 4
    s1_evals = s2.query_evaluations(session_id=sid1)
    assert len(s1_evals) == 1
    assert s1_evals[0]["passed"] is True
    s1_events = s2.query_events(session_id=sid1)
    assert any(e["kind"] == "solve_sol101" for e in s1_events)


# ---------------------------------------------------------------------------
# 8. P0-1: Block `Lagrange + AutoSPC` & expose raw `max_constraint_residual`
# ---------------------------------------------------------------------------


def test_p0_1_lagrange_auto_spc_blocked_and_constraint_residual_exposed():
    session = Session.from_bdf(str(CANTILEVER_BDF), units_tag="N-mm")

    # Reject Lagrange + AutoSPC at solve time (never silently corrupts displacements!)
    with pytest.raises(CapabilityMismatchError) as exc_info:
        session.solve_sol101(
            subcases=[10],
            constraint="lagrange",
            solver="faer_lu",
            enable_auto_spc=True,
        )
    msg = str(exc_info.value)
    assert "CAPABILITY_MISMATCH" in msg
    assert "AutoSPC" in msg or "enable_auto_spc" in msg

    # Reject Lagrange + AutoSPC in configure_subcase as well
    with pytest.raises(CapabilityMismatchError):
        session.configure_subcase(
            subcase_id=10,
            constraint="lagrange",
            solver="faer_lu",
            enable_auto_spc=True,
        )

    # Valid Lagrange + faer_lu (enable_auto_spc=False) succeeds with exact constraint satisfaction
    res = session.solve_sol101(
        subcases=[10],
        constraint="lagrange",
        solver="faer_lu",
        enable_auto_spc=False,
    )
    sc10 = res.subcase(10)
    assert sc10.max_constraint_residual < 1e-11
    assert sc10.equilibrium()["force_error"] < 1e-10
    assert sc10.max_displacement < 1e3


# ---------------------------------------------------------------------------
# 9. P0-2: Transactional solve attempts & result/field provenance
# ---------------------------------------------------------------------------


def test_p0_2_transactional_solve_attempts_and_result_provenance():
    s = Session.from_bdf(str(CANTILEVER_BDF), units_tag="N-mm")

    # 1. Accepted attempt #1: Lagrange + faer_lu
    r1 = s.solve_sol101(subcases=[10], constraint="lagrange", solver="faer_lu")
    assert r1.attempt_id == 1
    assert r1.effective_configs[10]["constraint_method"]["method"] == "lagrange"
    assert r1.effective_configs[10]["solver"]["solver"] == "faer_lu"
    sc1 = r1.subcase(10)
    assert sc1.attempt_id == 1
    assert sc1.effective_config["solver"]["solver"] == "faer_lu"
    assert s.last_failed_attempt is None

    # 2. Failed attempt #2: Lagrange + faer_llt -> raises CapabilityMismatchError,
    #    MUST NOT poison node.solve_configs or last_result!
    with pytest.raises(CapabilityMismatchError):
        s.solve_sol101(subcases=[10], constraint="lagrange", solver="faer_llt")

    failed = s.last_failed_attempt
    assert failed is not None
    assert failed["attempt_id"] == 2
    assert failed["error_code"] == "CAPABILITY_MISMATCH"
    assert failed["attempted_configs"]["10"]["solver"]["solver"] == "faer_llt"

    # Accepted last_result and smooth_stresses clearly report attempt_id == 1 + faer_lu provenance
    last = s.last_result
    assert last is not None
    assert last.attempt_id == 1
    assert last.effective_configs[10]["solver"]["solver"] == "faer_lu"

    smoothed = s.smooth_stresses(subcase_id=10, method="average")
    assert len(smoothed) >= 1
    for buf in smoothed.values():
        assert buf.attempt_id == 1
        assert buf.effective_config["solver"]["solver"] == "faer_lu"
        assert buf.effective_config["constraint_method"]["method"] == "lagrange"

    snaps = s.snapshot_list()
    cur_snap = next(item for item in snaps if item["is_current"])
    assert cur_snap["last_attempt_id"] == 1
    assert cur_snap["solve_configs"]["10"]["solver"]["solver"] == "faer_lu"
    assert cur_snap["effective_configs"]["10"]["solver"]["solver"] == "faer_lu"

    # 3. Default retry (no constraint/solver args!) retries using accepted Lagrange+faer_lu & SUCCEEDS!
    r3 = s.solve_sol101(subcases=[10])
    assert r3.attempt_id == 3
    assert r3.effective_configs[10]["constraint_method"]["method"] == "lagrange"
    assert r3.effective_configs[10]["solver"]["solver"] == "faer_lu"
    sc3 = r3.subcase(10)
    assert sc3.attempt_id == 3
    assert sc3.max_displacement == pytest.approx(sc1.max_displacement, rel=1e-12)
    assert sc3.displacement().attempt_id == 3
    assert sc3.displacement().effective_config["solver"]["solver"] == "faer_lu"


# ---------------------------------------------------------------------------
# 10. P1-6: SOL 106 inherits Session Budget.max_threads (1 when deterministic)
# ---------------------------------------------------------------------------


def test_p1_6_sol106_inherits_session_thread_budget():
    s = Session.from_builtin_drucker_prager(
        length=1.0,
        nx=2,
        ny=2,
        e=10000.0,
        nu=0.3,
        cohesion=20.0,
        phi_deg=30.0,
        psi_deg=30.0,
        hardening=500.0,
        traction=-150.0,
        plane_strain=True,
        max_threads=4,
    )

    res_par = s.solve_sol106([0.5], method="full_newton", solver="faer_lu", deterministic=False)
    assert res_par.thread_budget == 4

    res_det = s.solve_sol106([0.5], method="full_newton", solver="faer_lu", deterministic=True)
    assert res_det.thread_budget == 1
    assert res_det.max_displacement == pytest.approx(res_par.max_displacement, rel=1e-10)
    assert res_det.max_kappa == pytest.approx(res_par.max_kappa, rel=1e-10)

    stepper_par = s.create_sol106_stepper(method="full_newton", solver="faer_lu", deterministic=False)
    assert stepper_par.thread_budget == 4
    assert stepper_par.clone_state().thread_budget == 4
    step_out = stepper_par.step_increment(0.5, commit=True)
    assert step_out["converged"] is True

    stepper_det = s.create_sol106_stepper(method="full_newton", solver="faer_lu", deterministic=True)
    assert stepper_det.thread_budget == 1
    step_det = stepper_det.step_increment(0.5, commit=True)
    assert step_det["converged"] is True
    assert stepper_det.max_displacement == pytest.approx(stepper_par.max_displacement, rel=1e-10)


# ---------------------------------------------------------------------------
# 11. P1-7B: Structured Python exception attributes (no regex parsing needed!)
# ---------------------------------------------------------------------------


def test_p1_7_structured_python_exception_attributes():
    # (a) CapabilityMismatchError exposes .code, .domain, .message, .context, .causes, .suggestions
    s = Session.from_bdf(str(CANTILEVER_BDF), units_tag="N-mm")
    with pytest.raises(CapabilityMismatchError) as cap_exc:
        s.solve_sol101(subcases=[10], constraint="lagrange", solver="faer_llt")
    err = cap_exc.value
    assert err.code == "CAPABILITY_MISMATCH"
    assert isinstance(err.domain, str) and len(err.domain) > 0
    assert isinstance(err.message, str) and len(err.message) > 0
    assert isinstance(err.context, dict)
    assert isinstance(err.causes, list)
    assert isinstance(err.suggestions, list)

    # (b) NumericalFailureError on exact rank-deficient system exposes evidence-bounded faer_lu provenance!
    singular_bdf = "\n".join(
        [
            "SOL 101",
            "CEND",
            "SUBCASE 1",
            "  SPC = 1",
            "  MPC = 2",
            "  LOAD = 1",
            "BEGIN BULK",
            "GRID,1,,0.0,0.0,0.0",
            "GRID,2,,1.0,0.0,0.0",
            "GRID,3,,0.0,1.0,0.0",
            "CTRIA3,1,1,1,2,3",
            "PSHELL,1,1,1.0",
            "MAT1,1,1024.0,,0.0",
            "SPC1,1,2,1,2,3",
            "MPC,2,3,1,1.0,1,1,-1.0",
            "FORCE,1,2,,10.0,1.0,0.0,0.0",
            "ENDDATA",
        ]
    )
    case_sing, _ = _native.import_bdf_str(singular_bdf)
    s_sing = Session.from_case(case_sing)
    with pytest.raises(rsl.NumericalFailureError) as num_exc:
        s_sing.solve_sol101(
            subcases=[1],
            constraint="elimination",
            solver="faer_lu",
            enable_auto_spc=False,
        )
    nerr = num_exc.value
    assert nerr.code == "NUMERICAL_FAILURE"
    assert isinstance(nerr.domain, str) and len(nerr.domain) > 0
    assert isinstance(nerr.message, str) and len(nerr.message) > 0
    assert isinstance(nerr.context, dict)
    assert isinstance(nerr.causes, list)
    assert nerr.diagnostic_source == "faer_lu_probe_backsub"
    assert nerr.index_space == "solver_active_space"
    assert nerr.localization_confidence == "low_backsub_propagation"
    assert isinstance(nerr.candidate_indices, list)
    assert 1 <= len(nerr.candidate_indices) <= 8
    assert nerr.context["diagnostic_source"] == "faer_lu_probe_backsub"
    assert nerr.context["index_space"] == "solver_active_space"

    # (c) ConvergenceFailureError (subclass of NumericalFailureError) on cutback exhaustion!
    s_nl = Session.from_builtin_drucker_prager(
        length=1.0,
        nx=2,
        ny=2,
        e=10000.0,
        nu=0.3,
        cohesion=20.0,
        phi_deg=30.0,
        psi_deg=30.0,
        hardening=500.0,
        traction=-150.0,
        plane_strain=True,
    )
    with pytest.raises(rsl.ConvergenceFailureError) as conv_exc:
        s_nl.solve_sol106(
            [1.0],
            method="full_newton",
            solver="faer_lu",
            max_iters=1,
            line_search=False,
            initial_step_size=1.0,
            min_step_size=0.9,
            max_cutbacks=0,
        )
    cerr = conv_exc.value
    assert isinstance(cerr, rsl.NumericalFailureError)
    assert cerr.code == "NUMERICAL_FAILURE"
    assert isinstance(cerr.context, dict)
    assert cerr.context["total_cutbacks"] >= 1
    assert isinstance(cerr.causes, list) and len(cerr.causes) >= 1


# ---------------------------------------------------------------------------
# 12. P1-5: SOL 106 bounded anchors, path-dependence ([0.5] vs [0.5, 1.0, 0.5]),
#     and incompatible material/path rejection
# ---------------------------------------------------------------------------


def test_p1_5_sol106_path_aware_anchors_and_bounded_retention():
    session = Session.from_builtin_drucker_prager(
        length=1.0,
        nx=2,
        ny=2,
        e=10000.0,
        nu=0.3,
        cohesion=20.0,
        phi_deg=30.0,
        psi_deg=30.0,
        hardening=500.0,
        traction=-150.0,
        plane_strain=True,
    )

    # (a) Composite SOL 106 retains bounded anchors (max_anchors=2) over >= 8 increments!
    comp = session.solve_sol106(
        [1.0, 0.0],
        method="full_newton",
        solver="faer_lu",
        initial_step_size=0.25,
        max_step_size=0.25,
        max_anchors=2,
    )
    assert len(comp.increments()) >= 8
    assert comp.retained_anchor_count == 2
    anchors = comp.anchors()
    assert len(anchors) == 2
    last_anc = comp.last_anchor()
    assert last_anc is not None
    assert last_anc.path_cursor == comp.path_cursor
    assert last_anc.estimated_bytes > 0

    # (b) Path-dependence test: [0.5] vs [0.5, 1.0, 0.5] have identical load_factor=0.5
    #     but different plastic states and MUST NOT be cross-restored!
    stepper_mono = session.create_sol106_stepper(method="full_newton", solver="faer_lu")
    assert stepper_mono.step_increment(0.5, commit=True)["converged"] is True
    assert stepper_mono.path_cursor == [pytest.approx(0.5)]
    anchor_mono = stepper_mono.capture_anchor()
    assert anchor_mono.step_index == 1
    assert anchor_mono.load_factor == pytest.approx(0.5)
    assert anchor_mono.path_cursor == [pytest.approx(0.5)]
    assert anchor_mono.estimated_bytes > 0

    stepper_unload = session.create_sol106_stepper(method="full_newton", solver="faer_lu")
    assert stepper_unload.step_increment(0.5, commit=True)["converged"] is True
    assert stepper_unload.step_increment(1.0, commit=True)["converged"] is True
    assert stepper_unload.step_increment(0.5, commit=True)["converged"] is True
    assert stepper_unload.path_cursor == [pytest.approx(0.5), pytest.approx(1.0), pytest.approx(0.5)]
    anchor_unload = stepper_unload.capture_anchor()
    assert stepper_unload.max_kappa > stepper_mono.max_kappa + 1e-4

    # Direct compatibility checks on anchor_mono vs [0.5] and [0.5, 1.0, 0.5]
    assert anchor_mono.is_compatible_with(
        stepper_mono.model_version_hash, stepper_mono.material_version, [0.5]
    )
    assert not anchor_mono.is_compatible_with(
        stepper_mono.model_version_hash, stepper_mono.material_version, [0.5, 1.0, 0.5]
    )

    # Cross-path restore MUST be rejected with structured VersionMismatchError!
    assert not stepper_unload.is_anchor_compatible(anchor_mono)
    with pytest.raises(rsl.VersionMismatchError) as path_exc1:
        stepper_unload.restore_anchor(anchor_mono)
    assert path_exc1.value.code == "VERSION_MISMATCH"
    assert path_exc1.value.context["mismatch_kind"] == "path_cursor"

    assert not stepper_mono.is_anchor_compatible(anchor_unload)
    with pytest.raises(rsl.VersionMismatchError) as path_exc2:
        stepper_mono.restore_anchor(anchor_unload)
    assert path_exc2.value.code == "VERSION_MISMATCH"
    assert path_exc2.value.context["mismatch_kind"] == "path_cursor"

    # (c) Incompatible material version MUST be rejected!
    session_diff_mat = Session.from_builtin_drucker_prager(
        length=1.0,
        nx=2,
        ny=2,
        e=10000.0,
        nu=0.3,
        cohesion=35.0,  # Different cohesion!
        phi_deg=30.0,
        psi_deg=30.0,
        hardening=500.0,
        traction=-150.0,
        plane_strain=True,
    )
    stepper_diff_mat = session_diff_mat.create_sol106_stepper(method="full_newton", solver="faer_lu")
    assert not stepper_diff_mat.is_anchor_compatible(anchor_mono)
    with pytest.raises(rsl.VersionMismatchError) as mat_exc:
        stepper_diff_mat.restore_anchor(anchor_mono)
    assert mat_exc.value.code == "VERSION_MISMATCH"
    assert mat_exc.value.context["mismatch_kind"] == "material_version"

    # (d) Compatible resume onto a fresh stepper using a DIFFERENT Newton method succeeds!
    stepper_resume = session.create_sol106_stepper(
        method="modified_newton", solver="faer_lu", line_search=True
    )
    stepper_resume.restore_anchor(anchor_unload, expected_path_prefix=[0.5, 1.0, 0.5])
    assert stepper_resume.step_id == anchor_unload.step_index
    assert stepper_resume.current_load_factor == pytest.approx(0.5)
    assert stepper_resume.path_cursor == [pytest.approx(0.5), pytest.approx(1.0), pytest.approx(0.5)]
    assert stepper_resume.max_kappa == pytest.approx(stepper_unload.max_kappa, rel=1e-12)

    # Continue unloading from 0.5 -> 0.0 on both steppers and verify exact physical agreement!
    r_res = stepper_resume.step_increment(0.0, commit=True)
    r_ref = stepper_unload.step_increment(0.0, commit=True)
    assert r_res["converged"] is True and r_ref["converged"] is True
    assert stepper_resume.max_displacement == pytest.approx(stepper_unload.max_displacement, rel=1e-8)
    assert stepper_resume.max_kappa == pytest.approx(stepper_unload.max_kappa, rel=1e-10)


# ---------------------------------------------------------------------------
# 13. GIL release (`py.detach`) on heavy compute calls
# ---------------------------------------------------------------------------


def test_gil_released_during_heavy_rust_compute(tmp_path: Path):
    import threading
    import time

    stop = threading.Event()
    ticks = 0

    def heartbeat():
        nonlocal ticks
        while not stop.is_set():
            ticks += 1
            time.sleep(0.001)

    t = threading.Thread(target=heartbeat, daemon=True)
    t.start()
    try:
        s101 = Session.from_bdf(str(CANTILEVER_BDF), units_tag="N-mm")
        s101.solve_sol101(subcases=[10], solver="faer_llt")
        s101.smooth_stresses(subcase_id=10, method="average")
        s101.export_vtu(str(tmp_path / "gil_vtu"), subcase_id=10)

        s106 = Session.from_builtin_drucker_prager(
            length=1.0,
            nx=2,
            ny=2,
            e=10000.0,
            nu=0.3,
            cohesion=20.0,
            phi_deg=30.0,
            psi_deg=30.0,
            hardening=500.0,
            traction=-150.0,
            plane_strain=True,
        )
        s106.solve_sol106([1.0, 0.0], initial_step_size=0.25)
        stepper = s106.create_sol106_stepper()
        assert stepper.step_increment(0.5, commit=True)["converged"] is True
    finally:
        stop.set()
        t.join(timeout=2.0)

    assert ticks > 0


# ---------------------------------------------------------------------------
# 14. P1 White-Box: Zero-Copy Read-Only `CscMatrix` + SciPy Interop + Triplets
# ---------------------------------------------------------------------------


def test_p1_csc_matrix_zero_copy_readonly_and_scipy():
    import scipy.sparse as sp

    # (a) Build from vectorized NumPy triplets (summing duplicates)
    rows = np.array([0, 1, 1, 2, 2, 1], dtype=np.int64)
    cols = np.array([0, 0, 1, 1, 2, 1], dtype=np.int64)
    vals = np.array([10.0, -2.0, 15.0, -4.0, 20.0, 5.0], dtype=np.float64)
    mat = rsl.CscMatrix.from_triplets(3, 3, rows, cols, vals, storage="SymmetricLower")
    assert mat.nrows == 3
    assert mat.ncols == 3
    assert mat.shape == (3, 3)
    assert mat.nnz == 5
    assert mat.storage == "SymmetricLower"
    assert mat.pattern_version is None
    assert mat.numeric_version is None

    # Zero-copy read-only NumPy views sharing exact Rust pointers
    ptrs_np = mat.col_ptrs()
    rows_np = mat.row_indices()
    vals_np = mat.values()

    assert ptrs_np.ctypes.data == mat.col_ptrs_ptr()
    assert rows_np.ctypes.data == mat.row_indices_ptr()
    assert vals_np.ctypes.data == mat.values_ptr()
    assert ptrs_np.flags.writeable is False
    assert rows_np.flags.writeable is False
    assert vals_np.flags.writeable is False
    assert vals_np.flags.owndata is False

    # Mutating any view MUST raise ValueError: assignment destination is read-only
    with pytest.raises(ValueError, match="read-only"):
        vals_np[0] = 999.0
    with pytest.raises(ValueError, match="read-only"):
        rows_np[0] = 0
    with pytest.raises(ValueError, match="read-only"):
        ptrs_np[0] = 0
    with pytest.raises(ValueError):
        vals_np.flags.writeable = True

    # matvec honors SymmetricLower (sums both lower and reflected upper entries!)
    x = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    y = mat.matvec(x)
    # Full symmetric matrix: [[10, -2, 0], [-2, 20, -4], [0, -4, 20]]
    expected_dense = np.array(
        [[10.0, -2.0, 0.0], [-2.0, 20.0, -4.0], [0.0, -4.0, 20.0]],
        dtype=np.float64,
    )
    assert np.allclose(y, expected_dense @ x, rtol=1e-14, atol=1e-14)

    # Expand to General and verify zero-value-copy read-only SciPy CSC interop
    mat_gen = mat.expand_to_general()
    assert mat_gen.storage == "General"
    assert mat_gen.nnz == 7
    sp_csc = mat_gen.to_scipy_csc()
    assert isinstance(sp_csc, sp.csc_matrix)
    assert sp_csc.shape == (3, 3)
    assert sp_csc.data.ctypes.data == mat_gen.values_ptr()
    assert sp_csc.data.flags.writeable is False
    with pytest.raises(ValueError, match="read-only"):
        sp_csc.data[0] = 123.0
    assert np.allclose(sp_csc.toarray(), expected_dense, rtol=1e-14, atol=1e-14)
    assert np.allclose(sp_csc @ x, mat_gen.matvec(x), rtol=1e-14, atol=1e-14)

    # add_triplets updates sparse matrix cleanly without Python scalar loops
    mat_added = mat.add_triplets([0, 2], [0, 2], [5.0, 10.0])
    assert np.allclose(
        mat_added.expand_to_general().to_scipy_csc().toarray(),
        expected_dense + np.diag([5.0, 0.0, 10.0]),
        rtol=1e-14,
        atol=1e-14,
    )

    # Dropping Python CscMatrix holder keeps zero-copy NumPy views valid via ArcCscOwner
    vals_copy = vals_np.copy()
    del mat
    gc.collect()
    assert np.allclose(vals_np, vals_copy)

    # Verify version properties are populated on assembled PhysicalSystem / AlgebraicSystem matrices
    s = Session.from_builtin_uniaxial(length=1.0, nx=2, ny=2, e=1000.0, nu=0.3, traction=10.0)
    phys = s.assemble_linear_system()
    k_phys = phys.stiffness()
    assert k_phys.nrows == phys.num_dofs
    assert k_phys.ncols == phys.num_dofs
    assert k_phys.pattern_version is not None
    assert k_phys.numeric_version is not None
    assert k_phys.values().ctypes.data == k_phys.values_ptr()
    assert k_phys.values().flags.writeable is False


# ---------------------------------------------------------------------------
# 15. P1 White-Box SOL 101: Exact Match vs `solve_sol101` across Constraints,
#     Solvers, and Rotated `CD != 0` + `RBE2`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "constraint,solver,precond,tol",
    [
        ("elimination", "faer_llt", "identity", 1e-12),
        ("elimination", "faer_lu", "identity", 1e-12),
        ("elimination", "pcg", "jacobi", 1e-13),
        ("elimination", "gmres", "ilu0", 1e-13),
        ("elimination", "minres", "jacobi", 1e-13),
        ("penalty", "faer_llt", "identity", 1e-12),
        ("penalty", "faer_lu", "identity", 1e-12),
        ("lagrange", "faer_lu", "identity", 1e-12),
        ("lagrange", "gmres", "identity", 1e-13),
        ("lagrange", "minres", "identity", 1e-13),
    ],
)
def test_p1_whitebox_sol101_matches_composite_across_constraints_and_solvers(
    constraint: str, solver: str, precond: str, tol: float
):
    s_ref = Session.from_builtin_uniaxial(length=1.0, nx=2, ny=2, e=1000.0, nu=0.3, traction=10.0)
    ref = s_ref.solve_sol101(
        constraint=constraint,
        penalty_alpha=1e9,
        solver=solver,
        precond=precond,
        tol=tol,
        max_iters=5000,
        deterministic=True,
        smooth_stress=False,
    ).first_subcase()

    s_wb = Session.from_builtin_uniaxial(length=1.0, nx=2, ny=2, e=1000.0, nu=0.3, traction=10.0)
    out_wb = run_sol_101(
        s_wb,
        constraint=constraint,
        penalty_alpha=1e9,
        solver=solver,
        precond=precond,
        tol=tol,
        max_iters=5000,
        deterministic=True,
        smooth_stress=False,
    )
    wb = out_wb.result.first_subcase()

    assert np.allclose(
        wb.displacement().as_numpy(), ref.displacement().as_numpy(), rtol=1e-12, atol=1e-12
    )
    assert np.allclose(
        wb.reaction().as_numpy(), ref.reaction().as_numpy(), rtol=1e-12, atol=1e-12
    )
    assert np.allclose(
        wb.stress_gp().as_numpy(), ref.stress_gp().as_numpy(), rtol=1e-12, atol=1e-12
    )
    assert np.allclose(
        wb.strain_gp().as_numpy(), ref.strain_gp().as_numpy(), rtol=1e-12, atol=1e-12
    )
    assert wb.max_displacement == pytest.approx(ref.max_displacement, rel=1e-12, abs=1e-12)
    assert wb.max_constraint_residual == pytest.approx(
        ref.max_constraint_residual, rel=1e-10, abs=1e-12
    )
    assert wb.equilibrium()["force_error"] < 1e-10
    assert wb.equilibrium()["moment_error"] < 1e-10
    assert wb.backward_error < 1e-10


@pytest.mark.parametrize(
    "constraint,solver",
    [
        ("elimination", "faer_llt"),
        ("elimination", "faer_lu"),
        ("penalty", "faer_llt"),
        ("lagrange", "faer_lu"),
    ],
)
def test_p1_whitebox_sol101_rotated_cd_and_rbe2_exact_match(
    constraint: str, solver: str, tmp_path: Path
):
    s_ref = Session.from_bdf(str(CANTILEVER_BDF), units_tag="N-mm")
    ref = s_ref.solve_sol101(
        subcases=[10],
        constraint=constraint,
        penalty_alpha=1e11,
        penalty_cond_warn=1e15,
        solver=solver,
        deterministic=True,
        smooth_stress=False,
    ).subcase(10)

    s_wb = Session.from_bdf(str(CANTILEVER_BDF), units_tag="N-mm")
    phys = s_wb.assemble_linear_system(subcase_id=10, deterministic=True)
    assert phys.subcase_id == 10
    assert phys.has_local_frames is True
    assert phys.has_constraints is True

    out_wb = run_sol_101(
        s_wb,
        subcases=[10],
        constraint=constraint,
        penalty_alpha=1e11,
        penalty_cond_warn=1e15,
        solver=solver,
        deterministic=True,
        smooth_stress=True,
        smoothing_method="average",
        export_vtu_dir=tmp_path / f"wb_{constraint}_{solver}" if constraint == "elimination" and solver == "faer_llt" else None,
    )
    wb = out_wb.result.subcase(10)

    assert np.allclose(
        wb.displacement().as_numpy(), ref.displacement().as_numpy(), rtol=1e-12, atol=1e-12
    )
    assert np.allclose(
        wb.reaction().as_numpy(), ref.reaction().as_numpy(), rtol=1e-12, atol=1e-12
    )
    assert np.allclose(
        wb.stress_gp().as_numpy(), ref.stress_gp().as_numpy(), rtol=1e-12, atol=1e-12
    )
    assert np.allclose(
        wb.strain_gp().as_numpy(), ref.strain_gp().as_numpy(), rtol=1e-12, atol=1e-12
    )
    assert wb.max_displacement == pytest.approx(ref.max_displacement, rel=1e-12, abs=1e-12)
    eq_tol = 1e-8 if constraint == "penalty" else 1e-10
    assert wb.equilibrium()["force_error"] == pytest.approx(
        ref.equilibrium()["force_error"], rel=1e-10, abs=1e-12
    )
    assert wb.equilibrium()["moment_error"] == pytest.approx(
        ref.equilibrium()["moment_error"], rel=1e-10, abs=1e-12
    )
    assert wb.equilibrium()["force_error"] < eq_tol
    assert wb.equilibrium()["moment_error"] < eq_tol
    assert 10 in out_wb.smoothed_stresses and len(out_wb.smoothed_stresses[10]) >= 1
    if constraint == "elimination" and solver == "faer_llt":
        assert out_wb.vtu_export is not None
        assert Path(out_wb.vtu_export["pvd_path"]).is_file()


# ---------------------------------------------------------------------------
# 16. P1 White-Box: 3-Stage `analyze -> factorize -> solve` Multi-RHS Reuse
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("solver_name,expand", [("faer_llt", False), ("faer_lu", True)])
def test_p1_linear_solver_3stage_multi_rhs_reuse(solver_name: str, expand: bool):
    session = Session.from_builtin_uniaxial(length=1.0, nx=3, ny=2, e=1000.0, nu=0.3, traction=10.0)
    phys = session.assemble_linear_system(deterministic=True)
    sys, stack = phys.to_algebraic()
    sys = stack.apply_pass(sys, "elimination")
    if expand:
        sys = stack.apply_pass(sys, "expand_symmetry")

    solver = _native.LinearSolver(name=solver_name, deterministic=True)
    assert solver.is_direct is True
    sym = solver.analyze(sys)
    fac = solver.factorize(sys, sym)
    assert solver.symbolic_analyze_count == 1
    assert solver.factorize_count == 1
    assert sym.dim == sys.num_dofs
    assert fac.dim == sys.num_dofs

    rhs1 = sys.rhs().as_numpy().copy()
    rhs2 = 2.5 * rhs1 + np.linspace(0.1, 1.0, sys.num_dofs)

    u1_buf, berr1 = solver.solve(fac, rhs1)
    u2_buf, berr2 = solver.solve(fac, rhs2)

    # Same factorization reused across both solves (no extra analyze or factorize!)
    assert solver.symbolic_analyze_count == 1
    assert solver.factorize_count == 1
    assert berr1 < 1e-13
    assert berr2 < 1e-13

    k_red = sys.stiffness()
    assert np.linalg.norm(k_red.matvec(u1_buf) - rhs1, ord=np.inf) < 1e-11
    assert np.linalg.norm(k_red.matvec(u2_buf) - rhs2, ord=np.inf) < 1e-11

    # Also verify solve(fac, sys) produces identical result to solve(fac, rhs1)
    u1_sys_buf, berr1_sys = solver.solve(fac, sys)
    assert berr1_sys < 1e-13
    assert np.allclose(u1_sys_buf.as_numpy(), u1_buf.as_numpy(), rtol=1e-14, atol=1e-14)

    # Full recovery from u1 matches composite SOL 101
    u_phys = stack.recover(u1_buf)
    res = phys.recover_fields(u_phys, backward_error=berr1)
    ref = session.solve_sol101(solver=solver_name, deterministic=True, smooth_stress=False).first_subcase()
    assert np.allclose(
        res.displacement().as_numpy(), ref.displacement().as_numpy(), rtol=1e-12, atol=1e-12
    )


# ---------------------------------------------------------------------------
# 17. P1 White-Box: Lagrange + AutoSPC Refused with `CapabilityMismatchError`
# ---------------------------------------------------------------------------


def test_p1_whitebox_lagrange_plus_auto_spc_rejected():
    session = Session.from_bdf(str(CANTILEVER_BDF), units_tag="N-mm")

    # (a) Low-level primitive stack rejects auto_spc after lagrange
    phys = session.assemble_linear_system(subcase_id=10, deterministic=True)
    sys, stack = phys.to_algebraic()
    sys = stack.apply_pass(sys, "local_rotation")
    sys = stack.apply_pass(sys, "lagrange")
    assert sys.is_saddle_point is True

    with pytest.raises(CapabilityMismatchError) as exc_low:
        stack.apply_pass(sys, "auto_spc", tol=1e-12)
    assert exc_low.value.code == "CAPABILITY_MISMATCH"

    # (b) High-level `run_sol_101(...)` rejects lagrange + auto_spc
    with pytest.raises(CapabilityMismatchError) as exc_hi:
        run_sol_101(
            session,
            subcases=[10],
            constraint="lagrange",
            solver="faer_lu",
            enable_auto_spc=True,
            smooth_stress=False,
        )
    assert exc_hi.value.code == "CAPABILITY_MISMATCH"

    # (c) Also rejects lagrange + faer_llt
    with pytest.raises(CapabilityMismatchError) as exc_llt:
        run_sol_101(
            session,
            subcases=[10],
            constraint="lagrange",
            solver="faer_llt",
            smooth_stress=False,
        )
    assert exc_llt.value.code == "CAPABILITY_MISMATCH"


# ---------------------------------------------------------------------------
# 18. P1 White-Box: Custom Python Pass Hook `(forward_fn, recover_fn)` in NumPy
# ---------------------------------------------------------------------------


def test_p1_whitebox_custom_python_diagonal_scaling_pass():
    session = Session.from_bdf(str(CANTILEVER_BDF), units_tag="N-mm")
    ref = session.solve_sol101(
        subcases=[10],
        constraint="elimination",
        solver="faer_llt",
        deterministic=True,
        smooth_stress=False,
    ).subcase(10)

    hook_calls = {"forward": 0, "recover": 0}

    def numpy_diag_scale_forward(sys):
        """Pure-NumPy symmetric diagonal scaling D K D y = D f via zero-copy CSC views."""
        hook_calls["forward"] += 1
        k = sys.stiffness()
        ptrs = k.col_ptrs()
        rows = k.row_indices()
        vals = k.values()
        n = k.nrows
        assert vals.flags.writeable is False

        # Extract diagonal entries in vectorized NumPy
        col_ids = np.repeat(np.arange(n, dtype=np.int64), np.diff(ptrs).astype(np.intp))
        diag_mask = rows.astype(np.int64) == col_ids
        diag = np.zeros(n, dtype=np.float64)
        diag[col_ids[diag_mask]] = vals[diag_mask]
        d = 1.0 / np.sqrt(np.maximum(np.abs(diag), 1e-30))

        scaled_vals = vals * d[rows.astype(np.int64)] * d[col_ids]
        k_scaled = k.with_updated_values(scaled_vals)
        rhs_scaled = d * sys.rhs().as_numpy()
        return sys.with_system(k_scaled, rhs_scaled), d

    def numpy_diag_scale_recover(u_scaled, d):
        hook_calls["recover"] += 1
        assert u_scaled.flags.writeable is False
        return d * u_scaled

    out = run_sol_101(
        session,
        subcases=[10],
        constraint="elimination",
        solver="faer_llt",
        deterministic=True,
        custom_passes=[(numpy_diag_scale_forward, numpy_diag_scale_recover)],
        smooth_stress=False,
    )
    wb = out.result.subcase(10)

    assert hook_calls == {"forward": 1, "recover": 1}
    assert np.allclose(
        wb.displacement().as_numpy(), ref.displacement().as_numpy(), rtol=1e-12, atol=1e-12
    )
    assert np.allclose(
        wb.reaction().as_numpy(), ref.reaction().as_numpy(), rtol=1e-12, atol=1e-12
    )
    assert np.allclose(
        wb.stress_gp().as_numpy(), ref.stress_gp().as_numpy(), rtol=1e-12, atol=1e-12
    )
    assert wb.equilibrium()["force_error"] < 1e-10
    assert wb.equilibrium()["moment_error"] < 1e-10

    # Also test closure-style `(forward_fn(sys) -> new_sys, recover_fn(u) -> u)` + built-in scaling & reordering!
    closure_state: dict[str, np.ndarray] = {}

    def closure_scale_fwd(sys):
        k = sys.stiffness()
        scale = 3.0
        closure_state["scale"] = np.array([scale])
        return sys.with_system(k.with_updated_values(k.values() * scale), sys.rhs().as_numpy() * scale)

    def closure_scale_rec(u_in):
        assert closure_state["scale"][0] == 3.0
        return u_in

    out_combo = run_sol_101(
        session,
        subcases=[10],
        constraint="elimination",
        solver="faer_llt",
        enable_scaling=True,
        enable_reordering=True,
        deterministic=True,
        custom_passes=[(closure_scale_fwd, closure_scale_rec)],
        smooth_stress=False,
    )
    assert np.allclose(
        out_combo.result.subcase(10).displacement().as_numpy(),
        ref.displacement().as_numpy(),
        rtol=1e-12,
        atol=1e-12,
    )

    # Also verify tracing with `custom_passes` cleanly flags NonPortableWorkflowError on freeze()
    with trace_workflow("sol101_custom_pass", tier=ExecutionTier.TRACEABLE) as tr:
        s_tr = ops.load_deck(CANTILEVER_BDF, units_tag="N-mm")
        run_sol_101(
            s_tr,
            subcases=[10],
            custom_passes=[(numpy_diag_scale_forward, numpy_diag_scale_recover)],
        )
    with pytest.raises(NonPortableWorkflowError):
        tr.freeze()


# ---------------------------------------------------------------------------
# 19. P1 Tier-2: `PythonBatchConstitutive` — 1,000 GPs in EXACTLY 1 Python Call
# ---------------------------------------------------------------------------


def test_p1_python_batch_constitutive_1000_gps_single_call():
    E = 210_000.0
    nu = 0.3
    lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    mu = E / (2.0 * (1.0 + nu))
    c_iso = np.array(
        [
            [lam + 2.0 * mu, lam, lam, 0.0, 0.0, 0.0],
            [lam, lam + 2.0 * mu, lam, 0.0, 0.0, 0.0],
            [lam, lam, lam + 2.0 * mu, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, mu, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, mu, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, mu],
        ],
        dtype=np.float64,
    )

    n_gp = 1000
    rng = np.random.default_rng(2026)
    strains = rng.normal(scale=1e-3, size=(n_gp, 6)).astype(np.float64)

    call_count = 0

    def isotropic_elastic_batch(strains_2d, state):
        nonlocal call_count
        call_count += 1
        assert state is None
        assert strains_2d.shape == (n_gp, 6)
        assert strains_2d.flags.writeable is False
        stresses = strains_2d @ c_iso.T
        tangents = np.broadcast_to(c_iso, (strains_2d.shape[0], 6, 6))
        return stresses, tangents

    stresses_out, tangents_out = _native.eval_constitutive_batch_with_python(
        isotropic_elastic_batch,
        strains,
        mode="solid_3d",
        compute_tangents=True,
    )

    assert call_count == 1, f"Expected exactly 1 batched Python call for {n_gp} GPs, got {call_count}"
    assert stresses_out.shape == (n_gp, 6)
    assert tangents_out.shape == (n_gp, 6, 6)

    expected_stresses = strains @ c_iso.T
    expected_tangents = np.broadcast_to(c_iso, (n_gp, 6, 6))
    assert np.allclose(stresses_out, expected_stresses, rtol=1e-14, atol=1e-12)
    assert np.allclose(tangents_out, expected_tangents, rtol=1e-14, atol=1e-12)

    # Also test reusable PythonBatchConstitutive object with history state vars
    state_calls = 0

    def stateful_batch(strains_2d, state):
        nonlocal state_calls
        state_calls += 1
        assert state is not None
        assert state.shape == (1, n_gp)
        assert state.flags.writeable is False
        eq_strain = np.sqrt(np.sum(strains_2d**2, axis=1))[None, :]
        trial_state = state + eq_strain
        stresses = strains_2d @ c_iso.T
        return stresses, None, trial_state

    model = _native.PythonBatchConstitutive(
        stateful_batch, id="python.iso_stateful", state_vars=["kappa"]
    )
    assert model.id == "python.iso_stateful"
    assert model.state_vars == ["kappa"]
    init_state = np.full((1, n_gp), 0.5, dtype=np.float64)
    s2, t2, ts2 = model.evaluate_batch(
        strains, mode="solid_3d", compute_tangents=False, state=init_state
    )
    assert state_calls == 1
    assert t2 is None
    assert np.allclose(s2, expected_stresses, rtol=1e-14, atol=1e-12)
    assert ts2.shape == (1, n_gp)
    assert np.allclose(
        ts2,
        init_state + np.sqrt(np.sum(strains**2, axis=1))[None, :],
        rtol=1e-14,
        atol=1e-14,
    )


def test_whitebox_sol103_cantilever_modes_and_mass_assembly():
    """Wave 7: Python white-box SOL 103 (`sol_103.py` + `assemble_mass`)."""
    import math
    import rustulation as rl

    l = 2.0
    e_mod = 2.1e11
    rho = 7850.0
    area = 2.5e-3
    i_val = 0.05**4 / 12.0
    n_elem = 12
    dx = l / n_elem
    lines = [
        "SOL 103",
        "CEND",
        "SPC = 1",
        "METHOD = 1",
        "BEGIN BULK",
        "EIGRL, 1, , , 4",
        f"MAT1, 1, {e_mod:.6E}, , 0.3, {rho:.6E}",
        f"PBAR, 1, 1, {area:.8E}, {i_val:.8E}, {i_val:.8E}, {1.5 * i_val:.8E}",
        "SPC1, 1, 123456, 1",
    ]
    for i in range(n_elem + 1):
        gid = i + 1
        lines.append(f"GRID, {gid}, , {i * dx:.8f}, 0.0, 0.0")
        if i > 0:
            lines.append(f"CBAR, {i}, 1, {i}, {gid}, 0.0, 1.0, 0.0")
    lines.append("ENDDATA")
    case, rep = _native.import_bdf_str("\n".join(lines) + "\n")
    assert rep.is_lossless

    sess = rl.Session.from_case(case, max_threads=2)
    out = rl.sol_103.run_sol_103(sess, coupled_mass=True, tol=1e-9, include_mass_matrix=True)
    assert out.mass_matrix is not None
    assert out.mass_matrix.nrows == (n_elem + 1) * 6
    assert out.mass_matrix.nnz > 0

    sc = out.result.first_subcase()
    assert sc.coupled_mass is True
    assert sc.num_modes == 4
    assert sc.max_eigen_residual < 1e-9

    f1_exact = (1.87510407**2 / (2.0 * math.pi * l * l)) * math.sqrt(e_mod * i_val / (rho * area))
    f1_got = sc.frequencies_hz()[0]
    assert abs(f1_got - f1_exact) / f1_exact < 2e-3

    mode1 = sc.mode(1)
    phi_field = mode1.mode_shape()
    arr = phi_field.as_numpy()
    assert arr.shape == (n_elem + 1, 3)
    assert not arr.flags.writeable
    assert np.allclose(arr[0], 0.0, atol=1e-14)
    assert np.linalg.norm(arr[-1]) > 0.0


def test_whitebox_sol105_euler_column_buckling_and_geom_stiff():
    """Wave 7: Python white-box SOL 105 (`sol_105.py` + `assemble_geometric_stiffness`)."""
    import math
    import rustulation as rl

    l = 4.0
    e_mod = 2.0e11
    area = 1.0e-3
    i1 = 1.0e-6
    i2 = 4.0e-6
    p_ref = 1000.0
    n_elem = 10
    dx = l / n_elem
    lines = [
        "SOL 105",
        "CEND",
        "SPC = 1",
        "SUBCASE 1",
        "  LOAD = 1",
        "SUBCASE 2",
        "  STATSUB = 1",
        "  METHOD = 1",
        "BEGIN BULK",
        "EIGRL, 1, , , 2",
        f"MAT1, 1, {e_mod:.6E}, , 0.3",
        f"PBAR, 1, 1, {area:.6E}, {i1:.6E}, {i2:.6E}, 2.0E-6",
        "SPC1, 1, 123456, 1",
        f"FORCE, 1, {n_elem + 1}, 0, 1.0, -{p_ref:.4f}, 0.0, 0.0",
    ]
    for i in range(n_elem + 1):
        gid = i + 1
        lines.append(f"GRID, {gid}, , {i * dx:.6f}, 0.0, 0.0")
        if i > 0:
            lines.append(f"CBAR, {i}, 1, {i}, {gid}, 0.0, 1.0, 0.0")
    lines.append("ENDDATA")
    case, rep = _native.import_bdf_str("\n".join(lines) + "\n")
    assert rep.is_lossless

    sess = rl.Session.from_case(case, max_threads=2)
    out = rl.sol_105.run_sol_105(sess, include_geom_stiffness=True)
    assert 2 in out.geom_stiffness_matrices
    assert out.geom_stiffness_matrices[2].nnz > 0

    sc = out.result.first_subcase()
    assert sc.preload_subcase_id == 1
    assert sc.num_modes == 2
    assert sc.max_eigen_residual < 1e-9

    p_cr_exact = math.pi**2 * e_mod * i1 / (4.0 * l * l)
    p_cr_got = sc.buckling_factors()[0] * p_ref
    assert abs(p_cr_got - p_cr_exact) / p_cr_exact < 2e-4

    buck_mode1 = sc.mode(1).mode_shape().as_numpy()
    assert buck_mode1.shape == (n_elem + 1, 3)
    assert abs(buck_mode1[-1, 1]) > 0.0


# ---------------------------------------------------------------------------
# Wave 8 (`P1` v1.2): Auto-Solve Preflight & Zero-Copy `Arc<MeshIR>` Sharing
# ---------------------------------------------------------------------------


def test_p1_session_preflight_and_ops_preflight(tmp_path: Path):
    """Verify `session.preflight()` and `ops.preflight(...)` in Eager & Portable trace modes."""
    session = Session.from_bdf(str(CANTILEVER_BDF), units_tag="N-mm")
    rep = session.preflight()
    rep_via_ops = ops.preflight(session)
    assert rep == rep_via_ops

    summary = rep["summary"]
    assert summary["num_nodes"] == 13
    assert summary["num_elements"] == 2
    assert summary["num_dofs"] >= 36
    assert summary["num_subcases"] == 2
    assert summary["has_local_frames"] is True
    assert summary["has_mpc_or_rbe"] is True
    assert summary["has_springs_or_bushings"] is False
    assert summary["has_thermal_loads"] is False

    mem = rep["memory_estimate"]
    assert mem["estimate_stage"] == "symbolic_graph_heuristic"
    assert mem["estimated_stiffness_bytes"] > 0
    assert mem["estimated_direct_factor_bytes_low"] >= mem["estimated_stiffness_bytes"]
    assert mem["estimated_direct_factor_bytes_high"] >= mem["estimated_direct_factor_bytes_low"]
    assert mem["fits_budget"] is True
    assert len(mem["uncertainty_note"]) > 0

    recipes = rep["compatible_recipes"]
    assert len(recipes) > 0
    assert rep["recommended_recipe"]["recommended"] is True

    # Ensure ZERO forbidden combinations exist in compatible_recipes
    for r in recipes:
        cm = r["constraint_method"]["method"]
        solver_name = r["solver"]["solver"]
        if cm == "lagrange":
            assert r["enable_auto_spc"] is False, f"Forbidden Lagrange+AutoSPC: {r['recipe_id']}"
            assert solver_name not in ("faer_llt", "pcg"), (
                f"Forbidden Lagrange+{solver_name}: {r['recipe_id']}"
            )
        if solver_name in ("pcg", "minres"):
            assert r["precond"] != "ilu0", f"Forbidden {solver_name}+ilu0: {r['recipe_id']}"

    # Verify Lagrange + faer_lu (AutoSPC=False) IS offered as a valid alternative
    assert any(
        r["constraint_method"]["method"] == "lagrange"
        and r["solver"]["solver"] == "faer_lu"
        and r["enable_auto_spc"] is False
        for r in recipes
    )

    # Trace `ops.preflight(...)` as a dynamic `op_invocation` and replay purely in Rust!
    wf_path = tmp_path / "preflight_op_workflow.json"
    with trace_workflow("portable_preflight_op", tier=ExecutionTier.TRACEABLE) as wf:
        m = ops.build_builtin_model(nx=2, ny=2, node_id="build_m")
        ops.preflight(m, node_id="run_preflight")

    wf.freeze(wf_path)
    replay = replay_portable_workflow(str(wf_path))
    assert "run_preflight" in replay["op_outputs"]
    assert replay["op_outputs"]["run_preflight"]["summary"]["num_dofs"] == 18


def test_p1_zero_copy_mesh_sharing_across_mutations():
    """Verify 20 material mutations share 1 `Arc<MeshIR>` pointer (`unique_mesh_arcs == 1`)."""
    session = Session.from_builtin_uniaxial(
        length=2.0, nx=6, ny=6, e=210_000.0, nu=0.3, traction=100.0, thickness=1.0
    )
    root_mesh_ptr = session.mesh_ptr()
    mem_initial = session.memory_usage()
    assert mem_initial["unique_mesh_arcs"] == 1
    assert mem_initial["snapshot_mesh_bytes"] > 0

    mat_name = session.catalog()["materials"][0]["name"]
    for i in range(1, 21):
        session.apply_mutation(
            {
                "op": "update_material_param",
                "target": {"by": "name", "value": mat_name},
                "param": "E",
                "value": 210_000.0 + i * 2_500.0,
            },
            message=f"mat update {i}",
        )
        assert session.mesh_ptr() == root_mesh_ptr

    mem_after = session.memory_usage()
    assert mem_after["resident_snapshots"] == 21
    assert mem_after["unique_mesh_arcs"] == 1
    assert mem_after["unique_case_arcs"] == 21
    assert mem_after["snapshot_mesh_bytes"] == mem_initial["snapshot_mesh_bytes"]


# ---------------------------------------------------------------------------
# Wave 9 (P2): Symbolic `rs.Expr` + Zero-GIL `eval_batch` & `ExplicitStepper.step_chunk`
# ---------------------------------------------------------------------------


def test_p2_expr_symbolic_builder_eval_batch_json_and_error_rejection():
    """Verify `rs.Expr` symbolic operators, JSON round-trip, deterministic hash, and
    10,000-point GIL-released `eval_batch` matching NumPy to < 1e-14."""
    expr = (
        (rsl.Expr.X * 1.5).sin() * (rsl.Expr.Y * 2.0).cos()
        + (-0.3 * rsl.Expr.T).exp() * (abs(rsl.Expr.Z) + 1.0).sqrt()
        + (rsl.Expr.X - 0.5).step() * (rsl.Expr.var("amp") * (rsl.Expr.X ** 2).min(1.5))
    ).max(-3.0).clamp(-2.5, 2.5)

    # JSON serialization round-trip & canonical content hash stability
    raw_json = expr.to_json()
    parsed = json.loads(raw_json)
    assert parsed["kind"] == "clamp"
    reloaded = rsl.Expr.from_json(raw_json)
    assert reloaded.content_hash() == expr.content_hash()
    assert (expr + 1.0).content_hash() != expr.content_hash()

    # 10,000-point vectorized SoA evaluation (GIL released inside Rust)
    n = 10_000
    f = np.linspace(0.0, 1.0, n, dtype=np.float64)
    coords = np.column_stack([2.0 * f, -1.0 + 3.0 * f, (f - 0.5) * 4.0])
    t = 0.65
    amp = 0.8

    out = reloaded.eval_batch(coords, t=t, named={"amp": amp})
    assert isinstance(out, np.ndarray)
    assert out.shape == (n,)
    assert out.dtype == np.float64

    step_np = np.where(coords[:, 0] - 0.5 >= 0.0, 1.0, 0.0)
    expected = np.clip(
        np.maximum(
            np.sin(coords[:, 0] * 1.5) * np.cos(coords[:, 1] * 2.0)
            + np.exp(-0.3 * t) * np.sqrt(np.abs(coords[:, 2]) + 1.0)
            + step_np * (amp * np.minimum(coords[:, 0] ** 2, 1.5)),
            -3.0,
        ),
        -2.5,
        2.5,
    )
    assert np.max(np.abs(out - expected)) < 1e-14

    # Division-by-zero & NaN rejection raise NumericalFailureError
    div0 = 1.0 / rsl.X
    with pytest.raises(rsl.NumericalFailureError):
        div0.eval_batch(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64))


def test_p2_explicit_stepper_10000_steps_single_ffi_call_and_guards():
    """Verify `ExplicitStepper.step_chunk(10000)` and `run_explicit_chunk_demo` execute
    10,000 explicit central-difference steps in 1 Python FFI call with GIL released."""
    # (a) 4-DOF coupled spring-mass chain via `ExplicitStepper.chain`
    stepper = _native.ExplicitStepper.chain(
        masses=[1.0, 1.2, 0.9, 1.1],
        spring_k=[100.0, 80.0, 90.0, 70.0],
        u0=[0.1, -0.05, 0.08, -0.04],
        v0=[0.0, 0.2, -0.1, 0.05],
    )
    dt = stepper.critical_dt * 0.05
    outcome = stepper.step_chunk(max_steps=10_000, dt=dt)
    assert outcome["steps_executed"] == 10_000
    assert outcome["stop_reason"]["reason"] == "max_steps_reached"
    assert stepper.step_count == 10_000
    assert abs(outcome["final_energy"] - outcome["initial_energy"]) / outcome["initial_energy"] < 5e-3
    assert outcome["wall_ms"] < 200.0

    # (b) Exact `until_time` stopping and `StopCondition` guard trigger
    osc = _native.ExplicitStepper(masses=[1.0], stiffnesses=[16.0], u0=[1.0], v0=[0.0])
    guard_out = osc.step_chunk(
        max_steps=5_000,
        dt=1e-3,
        guards=[{"type": "max_value_exceeds", "field": "velocity", "threshold": 2.0}],
    )
    assert guard_out["stop_reason"]["reason"] == "guard_triggered"
    assert guard_out["stop_reason"]["name"] == "max_value_exceeds:velocity"
    assert guard_out["stop_reason"]["value"] > 2.0

    # (c) Unstable dt >= critical_dt rejected fail-closed
    with pytest.raises(rsl.NumericalFailureError):
        osc.step_chunk(max_steps=5, dt=osc.critical_dt)

    # (d) Convenience `run_explicit_chunk_demo` 10,000 steps in 1 call
    demo = _native.run_explicit_chunk_demo(max_steps=10_000, dt=1e-3)
    assert demo["steps_executed"] == 10_000
    assert demo["stop_reason"]["reason"] == "max_steps_reached"
    assert abs(demo["end_time"] - 10.0) < 1e-10
    assert demo["energy_rel_drift"] < 1e-4


# ---------------------------------------------------------------------------
# Wave 10 (§8.5): Mandatory CI Drift-Guard & Unified SOL Convergence Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "sol_name,trace_fn",
    [
        ("sol_101", rsl.sol_101.trace_canonical_sol_101),
        ("sol_103", rsl.sol_103.trace_canonical_sol_103),
        ("sol_105", rsl.sol_105.trace_canonical_sol_105),
        ("sol_106", rsl.sol_106.trace_canonical_sol_106),
        ("sol_108", rsl.sol_108.trace_canonical_sol_108),
        ("sol_109", rsl.sol_109.trace_canonical_sol_109),
        ("sol_111", rsl.sol_111.trace_canonical_sol_111),
        ("sol_112", rsl.sol_112.trace_canonical_sol_112),
    ],
)
def test_w10_mandatory_ci_drift_guard_embedded_sol_workflows(sol_name: str, trace_fn):
    """Mandatory CI drift-guard (§8.5): live-traces `sol_{101,103,105,106,108,109,111,112}.py` and asserts
    exact canonical JSON equality against `crates/control/workflows/sol_{101,103,105,106,108,109,111,112}.workflow.json`."""
    embedded_path = REPO_ROOT / "crates" / "l4-methods" / "control" / "workflows" / f"{sol_name}.workflow.json"
    assert embedded_path.is_file(), f"Missing embedded workflow JSON: {embedded_path}"

    live_json = trace_fn()
    embedded_json = embedded_path.read_text(encoding="utf-8")

    live_obj = json.loads(live_json)
    embedded_obj = json.loads(embedded_json)
    assert live_obj == embedded_obj, (
        f"Drift detected between live-traced {sol_name}.py and embedded {embedded_path}!\n"
        f"Re-freeze {embedded_path} from {sol_name}.py."
    )
    assert live_json.strip() == embedded_json.strip(), (
        f"Canonical JSON formatting mismatch for {embedded_path}"
    )


def test_w10_unified_sol101_eager_commits_snapshot_reuses_cache_and_enforces_p0():
    """Verify unified `run_sol_101` Eager path:
    1. Commits verified results transactionally into `Session` snapshot with `attempt_id`
       so `session.evaluate_target`, `session.smooth_stresses`, and `session.last_result` work.
    2. Reuses `SolverCache` across multi-subcase runs (`numeric_hits > 0`).
    3. Enforces P0-1 (`Lagrange + AutoSPC` / `Lagrange + faer_llt`) and P0-2 transactional
       isolation (failed `run_sol_101` leaves accepted snapshot & configs untouched!)."""
    # (a) Uniaxial builtin: run_sol_101 commits to Session -> evaluate_target & smooth_stresses work!
    sess = Session.from_builtin_uniaxial(
        length=1.0, nx=2, ny=2, e=1000.0, nu=0.3, traction=10.0, thickness=1.0, units_tag="SI"
    )
    out = run_sol_101(sess, constraint="elimination", solver="faer_llt")
    assert out.result.attempt_id == 1
    assert sess.last_result is not None
    assert sess.last_result.attempt_id == 1

    valid_target = {
        "name": "w10_uniaxial_exact",
        "quantities": [
            {
                "quantity_name": "displacement",
                "context": {
                    "units_tag": "SI",
                    "coord_frame": "Global",
                    "subcase_id": 1,
                    "step_id": 0,
                    "location": "Node",
                    "component_order": ["Tx", "Ty", "Tz"],
                    "smoothing_mode": "raw",
                    "property_group": None,
                },
                "tolerance": {
                    "abs_tol": 1e-10,
                    "rel_tol": 1e-9,
                    "ref_floor": 1e-8,
                    "tier": "L1",
                },
                "samples": [
                    {"external_id": 3, "gp_index": None, "values": [0.01, 0.0, 0.0]},
                ],
                "top_k": 3,
            }
        ],
    }
    eval_rep = sess.evaluate_target(valid_target, subcase_id=1)
    assert eval_rep["passed"] is True

    smoothed = sess.smooth_stresses(subcase_id=1, method="average")
    assert len(smoothed) >= 1
    for buf in smoothed.values():
        assert buf.attempt_id == 1

    # (b) Multi-subcase BDF: verify SolverCache numeric factorization reuse & P0-2 safety!
    s_bdf = Session.from_bdf(str(CANTILEVER_BDF), units_tag="N-mm")
    out_bdf = run_sol_101(s_bdf, constraint="elimination", solver="faer_llt", smooth_stress=False)
    assert out_bdf.result.attempt_id == 1
    assert set(out_bdf.result.subcase_ids) == {10, 20}
    assert out_bdf.result.subcase(20).factorization_reused is True
    assert s_bdf.solver_cache_stats()["numeric_hits"] >= 1

    # Failed attempt #2 (Lagrange + AutoSPC) MUST be rejected and NOT corrupt attempt #1!
    with pytest.raises(CapabilityMismatchError):
        run_sol_101(
            s_bdf,
            subcases=[10],
            constraint="lagrange",
            solver="faer_lu",
            enable_auto_spc=True,
        )
    failed = s_bdf.last_failed_attempt
    assert failed is not None
    assert failed["attempt_id"] == 2
    assert failed["error_code"] == "CAPABILITY_MISMATCH"
    assert s_bdf.last_result is not None
    assert s_bdf.last_result.attempt_id == 1
    assert s_bdf.last_result.effective_configs[10]["constraint_method"]["method"] == "elimination"


def test_w10_trace_and_portable_replay_all_four_sols_and_callback_rejection(tmp_path: Path):
    """Verify tracing + Portable replay of fine-grained `sol_101`, `sol_103`, `sol_105`, `sol_106`
    and exact `file:line` callback rejection for `post_ops` and `on_step_converged`."""
    # (a) Trace fine-grained SOL 101 -> verify ForEachSubcase + OpInvocation structure & replay
    with trace_workflow("w10_traced_sol101", tier=ExecutionTier.TRACEABLE) as wf101:
        m = ops.build_builtin_model(nx=2, ny=2, e=1000.0, nu=0.3, traction=10.0)
        run_sol_101(m, constraint="elimination", solver="faer_llt")
    spec101 = json.loads(wf101.freeze())
    assert any(n["kind"]["kind"] == "for_each_subcase" for n in spec101["nodes"])
    loop_node = next(n for n in spec101["nodes"] if n["kind"]["kind"] == "for_each_subcase")
    body_ops = [bn["op_id"] for bn in loop_node["kind"]["body"]]
    assert "fem.assemble_linear" in body_ops
    assert "pass.apply" in body_ops
    assert "solver.linear" in body_ops
    assert "pass.recover" in body_ops
    assert "fem.recover_fields" in body_ops
    rep101 = wf101.replay()
    assert len(rep101["subcases"]) == 1
    assert rep101["subcases"][0]["max_displacement"] == pytest.approx(
        float(np.hypot(0.01, -0.003)), rel=1e-9
    )

    # (b) Trace fine-grained SOL 106 on built-in Drucker-Prager specimen -> replay purely in Rust!
    with trace_workflow("w10_traced_sol106", tier=ExecutionTier.TRACEABLE) as wf106:
        m_dp = ops.build_builtin_drucker_prager(
            length=1.0,
            nx=2,
            ny=2,
            e=10000.0,
            nu=0.3,
            cohesion=20.0,
            phi_deg=30.0,
            psi_deg=30.0,
            hardening=500.0,
            traction=-150.0,
            plane_strain=True,
        )
        run_sol_106(m_dp, load_targets=[1.0, 0.0], initial_step_size=0.25)
    rep106 = wf106.replay()
    assert rep106["sol106"] is not None
    assert abs(rep106["sol106"]["final_load_factor"]) < 1e-12
    assert rep106["sol106"]["max_kappa"] > 1e-4
    assert rep106["sol106"]["equilibrium_force_error"] < 1e-9

    # (c) SOL 106 with Python `on_step_converged` callback MUST fail freeze with exact file:line!
    def my_step_cb(info, stepper):
        return None

    with trace_workflow("w10_sol106_cb_reject", tier=ExecutionTier.TRACEABLE) as wf106_bad:
        m_dp2 = ops.build_builtin_drucker_prager()
        cb_line = inspect.currentframe().f_lineno + 1
        run_sol_106(m_dp2, load_targets=[1.0], on_step_converged=my_step_cb)
    with pytest.raises(NonPortableWorkflowError) as exc106:
        wf106_bad.freeze()
    assert "NON_PORTABLE_WORKFLOW" in str(exc106.value)
    assert "my_step_cb" in str(exc106.value)
    assert Path(__file__).name in str(exc106.value)
    assert str(cb_line) in str(exc106.value)

    # (d) SOL 103 & SOL 105 trace + replay via BDF on disk!
    bdf103 = tmp_path / "cantilever_103.bdf"
    bdf103.write_text(
        "\n".join(
            [
                "SOL 103",
                "CEND",
                "SPC = 1",
                "METHOD = 1",
                "BEGIN BULK",
                "EIGRL, 1, , , 2",
                "MAT1, 1, 2.1E11, , 0.3, 7850.0",
                "PBAR, 1, 1, 2.5E-3, 5.20833333E-7, 5.20833333E-7, 7.8125E-7",
                "SPC1, 1, 123456, 1",
                "GRID, 1, , 0.0, 0.0, 0.0",
                "GRID, 2, , 1.0, 0.0, 0.0",
                "GRID, 3, , 2.0, 0.0, 0.0",
                "CBAR, 1, 1, 1, 2, 0.0, 1.0, 0.0",
                "CBAR, 2, 1, 2, 3, 0.0, 1.0, 0.0",
                "ENDDATA",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with trace_workflow("w10_traced_sol103", tier=ExecutionTier.TRACEABLE) as wf103:
        m103 = ops.load_deck(bdf103)
        rsl.sol_103.run_sol_103(m103, coupled_mass=True)
    rep103 = wf103.replay()
    assert len(rep103["sol103"]) == 1
    assert rep103["sol103"][0]["num_modes"] == 2
    assert rep103["sol103"][0]["max_eigen_residual"] < 1e-8

    bdf105 = tmp_path / "euler_105.bdf"
    bdf105.write_text(
        "\n".join(
            [
                "SOL 105",
                "CEND",
                "SPC = 1",
                "SUBCASE 1",
                "  LOAD = 1",
                "SUBCASE 2",
                "  STATSUB = 1",
                "  METHOD = 1",
                "BEGIN BULK",
                "EIGRL, 1, , , 2",
                "MAT1, 1, 2.0E11, , 0.3",
                "PBAR, 1, 1, 1.0E-3, 1.0E-6, 4.0E-6, 2.0E-6",
                "SPC1, 1, 123456, 1",
                "FORCE, 1, 3, 0, 1.0, -1000.0, 0.0, 0.0",
                "GRID, 1, , 0.0, 0.0, 0.0",
                "GRID, 2, , 2.0, 0.0, 0.0",
                "GRID, 3, , 4.0, 0.0, 0.0",
                "CBAR, 1, 1, 1, 2, 0.0, 1.0, 0.0",
                "CBAR, 2, 1, 2, 3, 0.0, 1.0, 0.0",
                "ENDDATA",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    with trace_workflow("w10_traced_sol105", tier=ExecutionTier.TRACEABLE) as wf105:
        m105 = ops.load_deck(bdf105)
        rsl.sol_105.run_sol_105(m105)
    rep105 = wf105.replay()
    assert len(rep105["sol105"]) == 1
    assert rep105["sol105"][0]["preload_subcase_id"] == 1
    assert rep105["sol105"][0]["num_modes"] == 2
    assert rep105["sol105"][0]["max_eigen_residual"] < 1e-8


def test_w11_sol108_and_sol111_eager_session_and_portable_replay(tmp_path: Path):
    """Wave 11: Verify SOL 108 (Direct) and SOL 111 (Modal) white-box Eager, Session.solve_sol108/111,
    and Portable workflow trace/replay match analytical SDOF response to < 1e-12."""
    import math

    k_val = 4000.0
    m_val = 1.0
    g_val = 0.05
    f0 = 10.0
    f_res = math.sqrt(k_val / m_val) / (2.0 * math.pi)
    freqs = [0.0, 5.0, f_res, 20.0]

    bdf108 = tmp_path / "sdof_108.bdf"
    bdf108.write_text(
        "\n".join(
            [
                "SOL 108",
                "CEND",
                "SPC = 1",
                "FREQUENCY = 10",
                "DLOAD = 20",
                "BEGIN BULK",
                f"PARAM,G,{g_val}",
                "GRID, 1, , 0.0, 0.0, 0.0",
                "GRID, 2, , 1.0, 0.0, 0.0",
                "SPC1, 1, 123456, 1",
                "SPC1, 1, 23456, 2",
                f"CELAS2, 1, {k_val}, 1, 1, 2, 1",
                f"CONM2, 2, 2, 0, {m_val}",
                f"DAREA, 30, 2, 1, {f0}",
                "TABLED1, 40",
                ", 0.0, 1.0, 100.0, 1.0, ENDT",
                "RLOAD1, 20, 30, , , 40",
                f"FREQ, 10, {freqs[0]}, {freqs[1]}, {freqs[2]:.12f}, {freqs[3]}",
                "ENDDATA",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    bdf111 = tmp_path / "sdof_111.bdf"
    bdf111.write_text(
        "\n".join(
            [
                "SOL 111",
                "CEND",
                "SPC = 1",
                "METHOD = 1",
                "FREQUENCY = 10",
                "DLOAD = 20",
                "BEGIN BULK",
                f"PARAM,G,{g_val}",
                "EIGRL, 1, , , 1",
                "GRID, 1, , 0.0, 0.0, 0.0",
                "GRID, 2, , 1.0, 0.0, 0.0",
                "SPC1, 1, 123456, 1",
                "SPC1, 1, 23456, 2",
                f"CELAS2, 1, {k_val}, 1, 1, 2, 1",
                f"CONM2, 2, 2, 0, {m_val}",
                f"DAREA, 30, 2, 1, {f0}",
                "TABLED1, 40",
                ", 0.0, 1.0, 100.0, 1.0, ENDT",
                "RLOAD1, 20, 30, , , 40",
                f"FREQ, 10, {freqs[0]}, {freqs[1]}, {freqs[2]:.12f}, {freqs[3]}",
                "ENDDATA",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sess108 = Session.from_bdf(str(bdf108))
    out108 = rsl.sol_108.run_sol_108(sess108)
    direct_res = sess108.solve_sol108()
    sc108_eager = out108.result.first_subcase()
    sc108_sess = direct_res.first_subcase()
    assert sc108_eager.num_frequencies == 4
    assert sc108_eager.max_backward_error < 1e-12

    sess111 = Session.from_bdf(str(bdf111))
    out111 = rsl.sol_111.run_sol_111(sess111, eigen_tol=1e-12)
    modal_res = sess111.solve_sol111(eigen_tol=1e-12)
    sc111_eager = out111.result.first_subcase()
    sc111_sess = modal_res.first_subcase()
    assert sc111_eager.num_modes_used == 1
    assert sc111_eager.num_frequencies == 4

    for idx, f_hz in enumerate(freqs):
        omega = 2.0 * math.pi * f_hz
        z_re = k_val - m_val * omega * omega
        z_im = g_val * k_val
        u_amp_exact = f0 / math.hypot(z_re, z_im)
        for sc in (sc108_eager, sc108_sess, sc111_eager, sc111_sess):
            pt = sc.response(idx)
            assert abs(pt.max_displacement_mag - u_amp_exact) / u_amp_exact < 1e-12

    # Trace + pure-Rust Portable replay for BOTH SOL 108 and SOL 111
    with trace_workflow("w11_traced_sol108", tier=ExecutionTier.TRACEABLE) as wf108:
        m108 = ops.load_deck(bdf108)
        rsl.sol_108.run_sol_108(m108)
    rep108 = wf108.replay()
    assert len(rep108["sol108"]) == 1
    assert rep108["sol108"][0]["max_backward_error"] < 1e-12

    with trace_workflow("w11_traced_sol111", tier=ExecutionTier.TRACEABLE) as wf111:
        m111 = ops.load_deck(bdf111)
        rsl.sol_111.run_sol_111(m111, eigen_tol=1e-12)
    rep111 = wf111.replay()
    assert len(rep111["sol111"]) == 1
    assert rep111["sol111"][0]["num_modes_used"] == 1
    assert abs(rep111["sol111"][0]["peak_displacement_mag"] - rep108["sol108"][0]["peak_displacement_mag"]) < 1e-12


def test_w12_sol109_and_sol112_unified_eager_session_and_portable_replay(tmp_path):
    """Verify SOL 109 (Direct Transient) and SOL 112 (Modal Transient) end-to-end in Python SDK:
    Eager white-box (`run_sol_109` / `run_sol_112`), `Session.solve_sol109` / `solve_sol112`,
    and Trace + Portable pure-Rust replay match analytical SDOF step response to < 1e-4 and each other to < 1e-11."""
    import math

    k_val = 400.0
    m_val = 1.0
    f0 = 10.0
    omega0 = math.sqrt(k_val / m_val)  # 20 rad/s
    dt = 0.0005
    n_steps = 400  # T = 0.2 s (~0.64 periods)

    bdf109 = tmp_path / "sdof_109.bdf"
    bdf109.write_text(
        "\n".join(
            [
                "SOL 109",
                "CEND",
                "SPC = 1",
                "DLOAD = 20",
                "TSTEP = 10",
                "BEGIN BULK",
                "GRID, 1, , 0.0, 0.0, 0.0",
                "GRID, 2, , 1.0, 0.0, 0.0",
                "SPC1, 1, 123456, 1",
                "SPC1, 1, 23456, 2",
                f"CELAS2, 1, {k_val}, 1, 1, 2, 1",
                f"CONM2, 2, 2, 0, {m_val}",
                f"DAREA, 30, 2, 1, {f0}",
                "TABLED1, 40",
                ", 0.0, 1.0, 10.0, 1.0, ENDT",
                "TLOAD1, 20, 30, , LOAD, 40",
                f"TSTEP, 10, {n_steps}, {dt}, 1",
                "ENDDATA",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    bdf112 = tmp_path / "sdof_112.bdf"
    bdf112.write_text(
        "\n".join(
            [
                "SOL 112",
                "CEND",
                "SPC = 1",
                "METHOD = 1",
                "DLOAD = 20",
                "TSTEP = 10",
                "BEGIN BULK",
                "EIGRL, 1, , , 1",
                "GRID, 1, , 0.0, 0.0, 0.0",
                "GRID, 2, , 1.0, 0.0, 0.0",
                "SPC1, 1, 123456, 1",
                "SPC1, 1, 23456, 2",
                f"CELAS2, 1, {k_val}, 1, 1, 2, 1",
                f"CONM2, 2, 2, 0, {m_val}",
                f"DAREA, 30, 2, 1, {f0}",
                "TABLED1, 40",
                ", 0.0, 1.0, 10.0, 1.0, ENDT",
                "TLOAD1, 20, 30, , LOAD, 40",
                f"TSTEP, 10, {n_steps}, {dt}, 1",
                "ENDDATA",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    sess109 = Session.from_bdf(str(bdf109))
    out109 = rsl.sol_109.run_sol_109(sess109)
    res109 = sess109.solve_sol109()
    sc109_eager = out109.result.first_subcase()
    sc109_sess = res109.first_subcase()
    assert sc109_eager.factorizations == 1
    assert sc109_eager.total_steps_executed == n_steps

    sess112 = Session.from_bdf(str(bdf112))
    out112 = rsl.sol_112.run_sol_112(sess112, eigen_tol=1e-12)
    res112 = sess112.solve_sol112(eigen_tol=1e-12)
    sc112_eager = out112.result.first_subcase()
    sc112_sess = res112.first_subcase()
    assert sc112_eager.num_modes_used == 1
    assert sc112_eager.total_steps_executed == n_steps

    u_static = f0 / k_val
    max_ana_err = 0.0
    max_diff_109_112 = 0.0
    for idx in range(sc109_eager.num_steps):
        p109 = sc109_eager.step(idx)
        p109_s = sc109_sess.step(idx)
        p112 = sc112_eager.step(idx)
        p112_s = sc112_sess.step(idx)
        t = p109.time
        u_exact = u_static * (1.0 - math.cos(omega0 * t))
        max_ana_err = max(max_ana_err, abs(p109.max_displacement - u_exact) / u_static)
        max_diff_109_112 = max(
            max_diff_109_112,
            abs(p109.max_displacement - p112.max_displacement),
            abs(p109.max_displacement - p109_s.max_displacement),
            abs(p112.max_displacement - p112_s.max_displacement),
        )
    assert max_ana_err < 1e-4, f"SDOF transient analytical error {max_ana_err} >= 1e-4"
    assert max_diff_109_112 < 1e-11, f"SOL 109 vs SOL 112 diff {max_diff_109_112} >= 1e-11"

    with trace_workflow("w12_traced_sol109", tier=ExecutionTier.TRACEABLE) as wf109:
        m109 = ops.load_deck(bdf109)
        rsl.sol_109.run_sol_109(m109)
    rep109 = wf109.replay()
    assert len(rep109["sol109"]) == 1
    assert rep109["sol109"][0]["factorizations"] == 1

    with trace_workflow("w12_traced_sol112", tier=ExecutionTier.TRACEABLE) as wf112:
        m112 = ops.load_deck(bdf112)
        rsl.sol_112.run_sol_112(m112, eigen_tol=1e-12)
    rep112 = wf112.replay()
    assert len(rep112["sol112"]) == 1
    assert rep112["sol112"][0]["num_modes_used"] == 1
    assert abs(rep112["sol112"][0]["peak_displacement"] - rep109["sol109"][0]["peak_displacement"]) < 1e-11


def test_w13_nlgeom_neohookean_and_contact_via_run_sol_106(tmp_path: Path):
    """Wave 13: Verify large-deformation Neo-Hookean 50% stretch and contact solve via `run_sol_106`."""
    import math
    # (a) Neo-Hookean C3D8 50% uniaxial stretch via Abaqus .inp + run_sol_106(nlgeom=True)
    mu = 10.0
    lam = 15.0
    c10 = mu / 2.0
    d1 = 2.0 / (lam + 2.0 * mu / 3.0)
    inp_nh = tmp_path / "w13_neohooke.inp"
    inp_nh.write_text(
        "\n".join(
            [
                "*HEADING",
                "Neo-Hookean 50pct Uniaxial Stretch",
                "*NODE",
                "1, 0.0, 0.0, 0.0",
                "2, 1.0, 0.0, 0.0",
                "3, 1.0, 1.0, 0.0",
                "4, 0.0, 1.0, 0.0",
                "5, 0.0, 0.0, 1.0",
                "6, 1.0, 0.0, 1.0",
                "7, 1.0, 1.0, 1.0",
                "8, 0.0, 1.0, 1.0",
                "*ELEMENT, TYPE=C3D8, ELSET=EALL",
                "1, 1, 2, 3, 4, 5, 6, 7, 8",
                "*MATERIAL, NAME=RUBBER",
                "*HYPERELASTIC, NEO HOOKE",
                f"{c10:.15f}, {d1:.15f}",
                "*SOLID SECTION, ELSET=EALL, MATERIAL=RUBBER",
                "*BOUNDARY",
                "1, 1, 3",
                "4, 1, 1",
                "5, 1, 1",
                "8, 1, 1",
                "2, 2, 3",
                "3, 3, 3",
                "5, 2, 2",
                "6, 2, 2",
                "*STEP, NLGEOM",
                "*STATIC",
                "*BOUNDARY",
                "2, 1, 1, 0.5",
                "3, 1, 1, 0.5",
                "6, 1, 1, 0.5",
                "7, 1, 1, 0.5",
                "*END STEP",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sess_nh = Session.from_inp(str(inp_nh))
    res_nh = run_sol_106(
        sess_nh,
        load_targets=[1.0],
        initial_step_size=1.0,
        rel_tol=1e-12,
        abs_tol=1e-13,
        nlgeom=True,
    )
    # Exact analytical Cauchy stress at lambda = 1.5
    lam_t = 0.85
    for _ in range(40):
        f_val = mu * (lam_t * lam_t - 1.0) + lam * (math.log(1.5) + 2.0 * math.log(lam_t))
        fp_val = 2.0 * mu * lam_t + 2.0 * lam / lam_t
        lam_t -= f_val / fp_val
    j_ex = 1.5 * lam_t * lam_t
    sig_xx_ex = (mu / j_ex) * (1.5 * 1.5 - 1.0) + (lam / j_ex) * math.log(j_ex)
    mean_s = res_nh.mean_stress()
    assert abs(mean_s[0] - sig_xx_ex) / sig_xx_ex < 1e-11
    assert res_nh.equilibrium()["force_error"] < 1e-12

    # Also verify solve_sol106(..., nlgeom=True) and create_sol106_stepper(..., nlgeom=True)
    res_nh2 = sess_nh.solve_sol106(load_targets=[1.0], initial_step_size=1.0, rel_tol=1e-12, nlgeom=True)
    assert abs(res_nh2.mean_stress()[0] - sig_xx_ex) / sig_xx_ex < 1e-11
    stepper = sess_nh.create_sol106_stepper(rel_tol=1e-12, nlgeom=True)
    st_info = stepper.step_increment(1.0, commit=True)
    assert st_info["converged"] is True
    assert abs(st_info["mean_stress"][0] - sig_xx_ex) / sig_xx_ex < 1e-11

    # (b) Two-block deformable contact with gap closure via Abaqus .inp + run_sol_106
    inp_c = tmp_path / "w13_contact.inp"
    inp_c.write_text(
        "\n".join(
            [
                "*HEADING",
                "Two-Block Contact Gap Closure",
                "*NODE",
                "1, 0.0, 0.0, 0.0",
                "2, 1.0, 0.0, 0.0",
                "3, 1.0, 1.0, 0.0",
                "4, 0.0, 1.0, 0.0",
                "5, 0.0, 1.01, 0.0",
                "6, 1.0, 1.01, 0.0",
                "7, 1.0, 2.01, 0.0",
                "8, 0.0, 2.01, 0.0",
                "*ELEMENT, TYPE=CPS4, ELSET=EALL",
                "1, 1, 2, 3, 4",
                "2, 5, 6, 7, 8",
                "*MATERIAL, NAME=EL",
                "*ELASTIC",
                "10000.0, 0.0",
                "*SOLID SECTION, ELSET=EALL, MATERIAL=EL",
                "1.0",
                "*SURFACE, NAME=SMAST",
                "1, S3",
                "*SURFACE, NAME=SSLAV",
                "2, S1",
                "*SURFACE INTERACTION, NAME=SI1",
                "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=HARD",
                "*CONTACT PAIR, INTERACTION=SI1, TYPE=NODE TO SURFACE",
                "SSLAV, SMAST",
                "*BOUNDARY",
                "1, 1, 2",
                "2, 2, 2",
                "8, 1, 1",
                "*STEP",
                "*STATIC",
                "*BOUNDARY",
                "7, 2, 2, -0.05",
                "8, 2, 2, -0.05",
                "*END STEP",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    sess_c = Session.from_inp(str(inp_c))
    res_c = run_sol_106(
        sess_c,
        load_targets=[1.0],
        initial_step_size=0.5,
        rel_tol=1e-11,
        abs_tol=1e-12,
    )
    assert res_c.contact_active_count == 2
    assert res_c.contact_max_penetration < 1e-8
    assert abs(res_c.contact_total_normal_force - 200.0) / 200.0 < 1e-7
    assert res_c.equilibrium()["force_error"] < 1e-12









