"""End-to-end verification of Rustulation's differentiating platform advantages in Python:
1. Opt-in zero-cost-when-off self-profiler (`with rl.profile():` + Chrome Trace / folded stacks)
2. Bare-matrix adaptive solver (`rl.select_solver`, `rl.auto_solve`, automatic Cholesky->LU fallback)
3. Pure-algebraic micro-operators on `StateBag` without any FEM `Session`
   (`solver.analyze`/`factorize`/`solve`, `precond.setup`/`solver.iterative` with AMG reuse,
   and interleaved custom Python operators over zero-copy NumPy views)
4. Four-tier extensibility smoke check (white-box ops, Tier-2 SoA Batch callback, Tier-3 ExprIR).
"""

import json
import numpy as np
import rustulation as rl
from rustulation import _native


def _make_tridiag_csc(n: int, diag: float = 4.0, off: float = -1.0, storage: str = "symmetric_lower"):
    rows, cols, vals = [], [], []
    for i in range(n):
        rows.append(i)
        cols.append(i)
        vals.append(diag)
        if i > 0:
            rows.append(i)
            cols.append(i - 1)
            vals.append(off)
            if storage == "general":
                rows.append(i - 1)
                cols.append(i)
                vals.append(off)
    return rl.CscMatrix.from_triplets(n, n, rows, cols, vals, storage=storage)


def test_bare_matrix_select_solver_and_auto_solve_with_fallback():
    # 1. SPD matrix -> direct faer_llt, tight budget -> PCG + AMG
    mat = _make_tridiag_csc(80, 4.0, -1.0)
    rhs = np.linspace(1.0, 2.0, 80)

    plan_fast = _native.select_solver(mat)
    assert plan_fast["primary"]["solver_id"] == "solver.faer_llt"

    plan_tight = _native.select_solver(mat, memory_budget_bytes=64)
    assert plan_tight["primary"]["solver_id"] == "solver.pcg"
    assert plan_tight["primary"]["precond_id"] == "precond.amg"

    u_dir, rep_dir = _native.auto_solve(mat, rhs)
    u_amg, rep_amg = _native.auto_solve(mat, rhs, memory_budget_bytes=64, tol=1e-11)
    assert rep_dir["selected_solver_id"] == "solver.faer_llt"
    assert rep_amg["selected_solver_id"] == "solver.pcg"
    assert rep_amg["selected_precond_id"] == "precond.amg"
    np.testing.assert_allclose(u_amg.as_numpy(), u_dir.as_numpy(), rtol=1e-8, atol=1e-10)

    # 2. Deceptive positive-diagonal indefinite matrix [[1, 3], [3, 1]] -> auto Cholesky -> LU fallback!
    deceptive = rl.CscMatrix.from_triplets(
        2, 2, [0, 1, 1], [0, 0, 1], [1.0, 3.0, 1.0], storage="symmetric_lower"
    )
    u_d, rep_d = _native.auto_solve(deceptive, [4.0, 4.0])
    assert rep_d["used_fallback"] is True
    assert rep_d["selected_solver_id"] == "solver.faer_lu"
    np.testing.assert_allclose(u_d.as_numpy(), [1.0, 1.0], atol=1e-12)


def test_pure_algebraic_statebag_micro_ops_and_custom_python_interleaving(tmp_path):
    assert not rl.profiler_enabled()
    trace_file = tmp_path / "pipeline.trace.json"

    n = 64
    mat = _make_tridiag_csc(n, 4.0, -1.0)
    b1 = np.arange(1, n + 1, dtype=np.float64)
    bag = rl.StateBag()
    bag.put_reduced_system("alg.sys", mat, b1)

    with rl.profile(trace_path=str(trace_file)) as prof:
        assert rl.profiler_enabled()
        # Direct 3-stage reuse
        r_a1 = bag.invoke_op("solver.analyze", {"algebraic": "alg.sys"}, {"symbolic": "alg.sym"}, {"solver": "faer_llt"})
        r_f1 = bag.invoke_op("solver.factorize", {"algebraic": "alg.sys", "symbolic": "alg.sym"}, {"numeric": "alg.num"})
        r_s1 = bag.invoke_op("solver.solve", {"algebraic": "alg.sys", "numeric": "alg.num"}, {"solution": "alg.sol"})
        assert r_a1["reused"] is False
        assert r_f1["reused"] is False
        assert r_s1["backward_error"] < 1e-13
        u1_buf = bag.get_linear_solution("alg.sol")
        u1 = u1_buf.as_numpy().copy()

        # Custom Python post-processing operator over shared zero-copy StateBag!
        scaled_buf = u1_buf.with_updated_values(u1 * 3.0)
        bag.put_field("py.scaled", scaled_buf)
        assert np.allclose(bag.get_field("py.scaled").as_numpy(), u1 * 3.0)

        # Iterative AMG preconditioner setup & reuse across RHS update
        r_p1 = bag.invoke_op("precond.setup", {"algebraic": "alg.sys"}, {"precond": "alg.pc"}, {"precond": "amg"})
        r_i1 = bag.invoke_op(
            "solver.iterative",
            {"algebraic": "alg.sys", "precond": "alg.pc"},
            {"solution": "alg.sol_it"},
            {"solver": "pcg", "tol": 1e-11, "max_iters": 500},
        )
        assert r_p1["reused"] is False
        assert r_i1["precond_reused"] is False
        np.testing.assert_allclose(bag.get_linear_solution("alg.sol_it").as_numpy(), u1, rtol=1e-9)

        bag.put_reduced_system("alg.sys", mat, b1 * 2.0, bump_rhs_only=True)
        r_p2 = bag.invoke_op("precond.setup", {"algebraic": "alg.sys"}, {"precond": "alg.pc"}, {"precond": "amg"})
        r_i2 = bag.invoke_op(
            "solver.iterative",
            {"algebraic": "alg.sys", "precond": "alg.pc"},
            {"solution": "alg.sol_it"},
            {"solver": "pcg", "tol": 1e-11, "max_iters": 500},
        )
        assert r_p2["reused"] is True
        assert r_i2["precond_reused"] is True
        np.testing.assert_allclose(bag.get_linear_solution("alg.sol_it").as_numpy(), u1 * 2.0, rtol=1e-9)

    assert not rl.profiler_enabled()
    rep = prof.report()
    assert rep["span_count"] >= 7
    assert "solver.factorize" in prof.summary_table(20)
    trace_data = json.loads(trace_file.read_text())
    assert len(trace_data["traceEvents"]) >= 7
    assert "operator:solver.iterative" in prof.folded_stacks()


def test_four_tier_extensibility_pipeline_smoke():
    # Tier-2 SoA Batch Python constitutive callback
    def linear_hooke_batch(strains_n6, _state):
        # Simple uniaxial E=1000 scaling on xx component for smoke check
        stresses = np.zeros_like(strains_n6)
        stresses[:, 0] = 1000.0 * strains_n6[:, 0]
        tangents = np.zeros((strains_n6.shape[0], 6, 6), dtype=np.float64)
        tangents[:, 0, 0] = 1000.0
        return stresses, tangents

    eps = np.zeros((16, 6), dtype=np.float64)
    eps[:, 0] = 0.002
    sig, dmat = _native.eval_constitutive_batch_with_python(linear_hooke_batch, eps)
    np.testing.assert_allclose(sig[:, 0], 2.0, atol=1e-12)
    assert dmat.shape == (16, 6, 6)

    # Tier-3 ExprIR zero-GIL symbolic bytecode
    expr = 100.0 * (1.0 + 0.5 * rl.X)
    coords = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float64)
    out = expr.eval_batch(coords, 0.0)
    np.testing.assert_allclose(out, [100.0, 150.0, 200.0], atol=1e-12)
