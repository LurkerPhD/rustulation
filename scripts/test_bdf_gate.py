#!/usr/bin/env python3
"""Unit tests for canonical BDF golden parser & zero-regression gate (`scripts/bdf_gate.py`)."""
from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from bdf_gate import (  # noqa: E402
    GOLDEN_STATUS_EXACT,
    GOLDEN_STATUS_MISMATCH,
    GOLDEN_STATUS_NO_REF,
    GOLDEN_STATUS_PARTIAL_COVERAGE,
    GOLDEN_STATUS_UNMATCHED,
    classify_golden_check,
    compare_against_baseline,
    compare_displacement_tables,
    make_no_ref_check,
    parse_f06_displacements,
    parse_f06_displacements_text,
    parse_fortran_float,
    parse_op2_oug_bytes,
)

# ---------------------------------------------------------------------------
# 1. Fortran 3-Digit Omitted-E Exponent & F06 / OP2 Parsing
# ---------------------------------------------------------------------------

SYNTHETIC_3DIGIT_EXP_F06 = """\
 OUTPUT FOR SUBCASE        1

                                                       D I S P L A C E M E N T S
                                              (in global coordinate system at each grid)
           GRID     COORD      T1            T2            T3            R1            R2            R3
                     SYS
              1        0  0.0           0.0           0.0           0.0           0.0           0.0
              2        0  0.0           0.0           0.0           0.0           0.0           0.0
              3        0  7.517151-106  5.000000E-70  1.127573-105  0.0           0.0           0.0
              4        0 -2.004574-105  5.000000E-70 -8.018294-106  0.0           0.0           0.0
              5        0  0.0           0.0           0.0           0.0           0.0           0.0
              6        0  0.0           0.0           0.0           0.0           0.0           0.0
              7        0 -3.132146-106  5.000000E-70  1.879288-105  0.0           0.0           0.0
              8        0 -1.603659-105  5.000000E-70  2.004574-105  1.234+102     0.0           0.0
                         ------------- ------------- ------------- ------------- ------------- -------------
                MAX* :    7.517151-106  5.000000E-70  2.004574-105  1.234+102     0.0           0.0
"""


def test_parse_fortran_float_standard_and_omitted_e() -> None:
    assert parse_fortran_float("0.0") == 0.0
    assert parse_fortran_float("5.000000E-70") == pytest.approx(5.0e-70, rel=1e-12)
    assert parse_fortran_float("1.234D-05") == pytest.approx(1.234e-5, rel=1e-12)
    assert parse_fortran_float("7.517151-106") == pytest.approx(7.517151e-106, rel=1e-12)
    assert parse_fortran_float("-2.004574-105") == pytest.approx(-2.004574e-105, rel=1e-12)
    assert parse_fortran_float("1.234+102") == pytest.approx(1.234e102, rel=1e-12)
    assert parse_fortran_float("1.-100") == pytest.approx(1.0e-100, rel=1e-12)
    assert parse_fortran_float(".5-105") == pytest.approx(5.0e-106, rel=1e-12)


def test_parse_f06_displacements_parses_all_8_nodes_with_3digit_exponents(tmp_path: Path) -> None:
    f06_file = tmp_path / "three_digit_exp.F06"
    f06_file.write_text(SYNTHETIC_3DIGIT_EXP_F06, encoding="latin-1")

    parsed = parse_f06_displacements(f06_file)
    assert list(parsed.keys()) == [1]
    sc1 = parsed[1]
    assert sorted(sc1.keys()) == [1, 2, 3, 4, 5, 6, 7, 8]

    # Nodes 3, 4, 7, 8 with omitted-E 3-digit exponents must ALL be parsed cleanly
    assert sc1[3][0] == 0
    assert sc1[3][1][0] == pytest.approx(7.517151e-106, rel=1e-12)
    assert sc1[3][1][1] == pytest.approx(5.0e-70, rel=1e-12)
    assert sc1[3][1][2] == pytest.approx(1.127573e-105, rel=1e-12)

    assert sc1[4][1][0] == pytest.approx(-2.004574e-105, rel=1e-12)
    assert sc1[4][1][1] == pytest.approx(5.0e-70, rel=1e-12)
    assert sc1[4][1][2] == pytest.approx(-8.018294e-106, rel=1e-12)

    assert sc1[7][1][0] == pytest.approx(-3.132146e-106, rel=1e-12)
    assert sc1[8][1][0] == pytest.approx(-1.603659e-105, rel=1e-12)
    assert sc1[8][1][3] == pytest.approx(1.234e102, rel=1e-12)


def test_parse_f06_msc_multisubcase_and_omitted_e() -> None:
    text = """\
0    SUBCASE 1
                                             D I S P L A C E M E N T   V E C T O R
      POINT ID.   TYPE          T1             T2             T3             R1             R2             R3
             1      G      1.000000E-03   0.0            0.0            0.0            0.0            0.0
             2      G      7.517151-106  -2.004574-105   0.0            0.0            0.0            0.0
0    SUBCASE 2
                                             D I S P L A C E M E N T   V E C T O R
      POINT ID.   TYPE          T1             T2             T3             R1             R2             R3
             1      G      2.000000E-03   0.0            0.0            0.0            0.0            0.0
             2      G      3.000000E-03   0.0            0.0            0.0            0.0            0.0
"""
    parsed = parse_f06_displacements_text(text)
    assert sorted(parsed.keys()) == [1, 2]
    assert len(parsed[1]) == 2
    assert len(parsed[2]) == 2
    assert parsed[1][2][1][0] == pytest.approx(7.517151e-106, rel=1e-12)
    assert parsed[2][2][1][0] == pytest.approx(3.0e-3, rel=1e-12)


def test_parse_op2_oug_bytes_extracts_all_subcases() -> None:
    def wrap_rec(payload: bytes) -> bytes:
        n = len(payload)
        return struct.pack("<i", n) + payload + struct.pack("<i", n)

    def make_header(sc_id: int) -> bytes:
        ints = [0] * 146
        ints[3] = sc_id
        return wrap_rec(struct.pack("<146i", *ints))

    def make_oug_rows(rows: list[tuple[int, float, float, float]]) -> bytes:
        buf = bytearray()
        for gid, t1, t2, t3 in rows:
            buf += struct.pack("<ii6f", gid * 10 + 1, 1, t1, t2, t3, 0.0, 0.0, 0.0)
        return wrap_rec(bytes(buf))

    raw = (
        wrap_rec(b"OUGV1   ")
        + make_header(1)
        + make_oug_rows([(10, 0.0, 0.0, 0.0), (20, 1.0e-3, 0.0, 0.0)])
        + make_header(2)
        + make_oug_rows([(10, 0.0, 0.0, 0.0), (20, 2.5e-3, -1.0e-3, 0.0)])
    )
    parsed = parse_op2_oug_bytes(raw, expected_nodes=2)
    assert sorted(parsed.keys()) == [1, 2]
    assert parsed[1][20][0] == pytest.approx(1.0e-3, rel=1e-6)
    assert parsed[2][20][0] == pytest.approx(2.5e-3, rel=1e-6)
    assert parsed[2][20][1] == pytest.approx(-1.0e-3, rel=1e-6)


# ---------------------------------------------------------------------------
# 2. Strict Subcase & Node Coverage Golden Comparison
# ---------------------------------------------------------------------------

def test_missing_subcase_does_not_fall_back_to_subcase_1() -> None:
    computed = {
        1: {1: [0.0, 0.0, 0.0], 2: [1.0e-3, 0.0, 0.0]},
        2: {1: [0.0, 0.0, 0.0], 2: [2.0e-3, 0.0, 0.0]},
    }
    reference = {
        1: {1: (0, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 2: (0, [1.0e-3, 0.0, 0.0, 0.0, 0.0, 0.0])},
    }

    res = compare_displacement_tables(
        computed,
        reference,
        requested_subcases=[1, 2],
        model_nodes=2,
        ref_path="ref.F06",
    )
    assert res["status"] == GOLDEN_STATUS_UNMATCHED
    assert res["golden_status"] == "missing_subcase"
    assert res["missing_subcases"] == [2]
    assert classify_golden_check(res) == GOLDEN_STATUS_UNMATCHED

    # Single requested subcase 2 when only subcase 1 exists must NEVER fall back to 1
    res2 = compare_displacement_tables(
        {2: computed[2]},
        reference,
        requested_subcases=[2],
        model_nodes=2,
        ref_path="ref.F06",
    )
    assert res2["status"] == GOLDEN_STATUS_UNMATCHED
    assert res2["golden_status"] == "missing_subcase"
    assert res2["missing_subcases"] == [2]


def test_partial_node_coverage_rejected_cleanly() -> None:
    # Case A: reference has 8 nodes, computed only matches 4
    ref_8 = {1: {g: [0.0, 1.0e-3 if g >= 5 else 0.0, 0.0] for g in range(1, 9)}}
    comp_4 = {1: {g: [0.0, 0.0, 0.0] for g in range(1, 5)}}
    res_a = compare_displacement_tables(comp_4, ref_8, requested_subcases=[1], model_nodes=8)
    assert res_a["status"] == GOLDEN_STATUS_PARTIAL_COVERAGE
    assert res_a["matched_nodes"] == 4
    assert res_a["expected_ref_nodes"] == 8
    assert classify_golden_check(res_a) == GOLDEN_STATUS_PARTIAL_COVERAGE

    # Case B: broken ref parser only parsed 4/8 rows of a full 8-node model
    ref_4 = {1: {g: [0.0, 0.0, 0.0] for g in (1, 2, 5, 6)}}
    comp_8 = {1: {g: [0.0, 5.0e-70 if g in (3, 4, 7, 8) else 0.0, 0.0] for g in range(1, 9)}}
    res_b = compare_displacement_tables(comp_8, ref_4, requested_subcases=[1], model_nodes=8)
    assert res_b["status"] == GOLDEN_STATUS_PARTIAL_COVERAGE
    assert res_b["matched_nodes"] == 4
    assert res_b["required_nodes"] == 8

    # Both must fail the strict regression gate
    base = [{"id": "deck_partial", "status": "FAIL_CLOSED_UNSUPPORTED_PHYSICS"}]
    cur = [{
        "id": "deck_partial",
        "status": "PASS_SOLVE",
        "max_backward_error": 1e-16,
        "max_eq_force_error": 1e-15,
        "max_eq_moment_error": 1e-15,
        "golden_check": res_a,
    }]
    gate = compare_against_baseline(cur, {"results": base})
    assert gate["gate_passed"] is False
    assert gate["golden_summary"][GOLDEN_STATUS_PARTIAL_COVERAGE] == 1
    assert any(f["reason"] == "golden_partial_coverage" for f in gate["absolute_quality_failures"])


def test_zero_matched_nodes_and_mismatch_categorization() -> None:
    comp = {1: {101: [1.0, 0.0, 0.0]}}
    ref_disjoint = {1: {202: [1.0, 0.0, 0.0]}}
    res_zero = compare_displacement_tables(comp, ref_disjoint, requested_subcases=[1], model_nodes=1)
    assert res_zero["status"] == GOLDEN_STATUS_UNMATCHED
    assert res_zero["matched_nodes"] == 0

    ref_bad = {1: {101: [0.5, 0.0, 0.0]}}
    res_bad = compare_displacement_tables(comp, ref_bad, requested_subcases=[1], model_nodes=1)
    assert res_bad["status"] == GOLDEN_STATUS_MISMATCH
    assert res_bad["max_rel_err"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 3. Audit Counterexamples (#1 new_bad_solve, #2 lost_reference, #3 missing_case)
# ---------------------------------------------------------------------------

def test_three_audit_counterexamples_all_fail_gate() -> None:
    good = dict(
        id="x",
        status="PASS_SOLVE",
        max_eq_force_error=1e-12,
        golden_check={"max_rel_err": 1e-9},
    )
    bad = dict(good, max_eq_force_error=0.1, golden_check={"max_rel_err": 0.3})

    # Counterexample #1: formerly unsupported deck unlocks with bad equilibrium & bad golden error
    res1 = compare_against_baseline(
        [bad],
        {"results": [dict(id="x", status="FAIL_CLOSED_UNSUPPORTED_PHYSICS")]},
    )
    assert res1["gate_passed"] is False
    reasons1 = {f["reason"] for f in res1["absolute_quality_failures"]}
    assert "eq_force_error_exceeds_tol" in reasons1
    assert "golden_mismatch" in reasons1

    # Counterexample #2: existing PASS_SOLVE loses its golden reference
    res2 = compare_against_baseline(
        [dict(good, golden_check=None)],
        {"results": [good]},
    )
    assert res2["gate_passed"] is False
    assert len(res2["lost_references"]) == 1
    assert res2["lost_references"][0]["reason"] == "golden_reference_lost"

    # Counterexample #3: existing baseline deck silently disappears in full mode
    res3 = compare_against_baseline([], {"results": [good]})
    assert res3["gate_passed"] is False
    assert len(res3["missing_cases"]) == 1
    assert res3["missing_cases"][0]["id"] == "x"


def test_absolute_quality_rejects_non_finite_and_high_backward_error() -> None:
    base = [{"id": "d1", "status": "FAIL_CLOSED_UNSUPPORTED_PHYSICS"}]
    nan_rec = {
        "id": "d1",
        "status": "PASS_SOLVE",
        "max_displacement": float("nan"),
        "max_backward_error": 1e-16,
        "max_eq_force_error": 1e-15,
        "max_eq_moment_error": 1e-15,
        "golden_check": make_no_ref_check(),
    }
    r_nan = compare_against_baseline([nan_rec], {"results": base})
    assert r_nan["gate_passed"] is False
    assert any(f["reason"] == "non_finite_metric" for f in r_nan["absolute_quality_failures"])

    bw_rec = dict(nan_rec, max_displacement=1.0, max_backward_error=1e-4)
    r_bw = compare_against_baseline([bw_rec], {"results": base})
    assert r_bw["gate_passed"] is False
    assert any(
        f["reason"] == "backward_error_exceeds_tol"
        for f in r_bw["absolute_quality_failures"]
    )

    # Non-MPC deck with high moment error must fail
    eqm_rec = dict(nan_rec, max_displacement=1.0, max_eq_moment_error=2.05e-2)
    r_eqm = compare_against_baseline([eqm_rec], {"results": base})
    assert r_eqm["gate_passed"] is False
    assert any(
        f["reason"] == "eq_moment_error_exceeds_tol"
        for f in r_eqm["absolute_quality_failures"]
    )

    # Even an MPC deck with eq_F = 0.1 must fail hard
    mpc_bad_f = dict(
        nan_rec,
        max_displacement=1.0,
        has_mpc=True,
        max_eq_force_error=0.1,
        max_eq_moment_error=2.05e-2,
    )
    r_mpc_bad = compare_against_baseline([mpc_bad_f], {"results": base})
    assert r_mpc_bad["gate_passed"] is False
    assert any(
        f["reason"] == "eq_force_error_exceeds_tol"
        for f in r_mpc_bad["absolute_quality_failures"]
    )


# ---------------------------------------------------------------------------
# 4. Subset Mode Completeness Check
# ---------------------------------------------------------------------------

def test_subset_mode_requires_explicit_expected_ids_and_detects_drops() -> None:
    d1 = {
        "id": "repo/a.bdf",
        "status": "PASS_SOLVE",
        "max_backward_error": 1e-16,
        "max_eq_force_error": 1e-15,
        "max_eq_moment_error": 1e-15,
        "golden_check": {
            "status": GOLDEN_STATUS_EXACT,
            "golden_status": GOLDEN_STATUS_EXACT,
            "matched_nodes": 8,
            "expected_ref_nodes": 8,
            "max_rel_err": 1e-9,
        },
    }
    d2 = dict(d1, id="repo/b.bdf")
    d3 = {"id": "other/c.bdf", "status": "FAIL_CLOSED_UNSUPPORTED_PHYSICS"}
    baseline = {"results": [d1, d2, d3]}

    # Subset without expected_ids must raise ValueError
    with pytest.raises(ValueError, match="expected_ids"):
        compare_against_baseline([d1, d2], baseline, mode="subset")

    # Complete subset passes even though d3 is outside expected_ids
    ok = compare_against_baseline(
        [d1, d2], baseline, mode="subset", expected_ids=["repo/a.bdf", "repo/b.bdf"]
    )
    assert ok["gate_passed"] is True
    assert ok["expected_decks"] == 2
    assert ok["compared_decks"] == 2
    assert ok["missing_cases"] == []

    # Dropping one selected ID in subset mode fails hard
    dropped = compare_against_baseline(
        [d1], baseline, mode="subset", expected_ids=["repo/a.bdf", "repo/b.bdf"]
    )
    assert dropped["gate_passed"] is False
    assert [m["id"] for m in dropped["missing_cases"]] == ["repo/b.bdf"]


# ---------------------------------------------------------------------------
# 5. Clean Passing Baseline (incl. Non-Rigid MPC & Negative Tests)
# ---------------------------------------------------------------------------

def test_clean_passing_baseline_with_non_rigid_mpc_and_negative_tests() -> None:
    standard_pass = {
        "id": "MYSTRAN_Validation/decks/vic/6/NAS S30 3 digit exponent 1.bdf",
        "status": "PASS_SOLVE",
        "max_backward_error": 9.86e-17,
        "max_eq_force_error": 9.86e-32,
        "max_eq_moment_error": 5.14e-32,
        "golden_check": {
            "status": GOLDEN_STATUS_EXACT,
            "golden_status": GOLDEN_STATUS_EXACT,
            "matched_nodes": 8,
            "expected_ref_nodes": 8,
            "required_nodes": 8,
            "max_rel_err": 9.01e-16,
        },
    }
    mpc_pass = {
        "id": "MYSTRAN_Validation/decks/vic/12/S30 Solid MPC 2 terms coupled.bdf",
        "status": "PASS_SOLVE",
        "has_mpc": True,
        "max_backward_error": 5.07e-17,
        "max_eq_force_error": 7.34e-16,
        "max_eq_moment_error": 2.05e-2,
        "golden_check": {
            "status": GOLDEN_STATUS_EXACT,
            "golden_status": GOLDEN_STATUS_EXACT,
            "matched_nodes": 28,
            "expected_ref_nodes": 28,
            "required_nodes": 28,
            "max_rel_err": 1.94e-7,
        },
    }
    no_ref_pass = {
        "id": "MYSTRAN_Validation/decks/CHEXA.bdf",
        "status": "PASS_SOLVE",
        "max_backward_error": 1.94e-16,
        "max_eq_force_error": 1.41e-16,
        "max_eq_moment_error": 4.89e-16,
        "golden_check": make_no_ref_check(),
    }
    exp_sing = {
        "id": "MYSTRAN_Validation/decks/vic/4/NAS S30 solid BANDED BAILOUT default.bdf",
        "status": "EXPECTED_SINGULAR_FAIL",
    }
    parse_err = {
        "id": "NASTRAN-95/inp/t09071a.inp",
        "status": "PARSE_ERROR",
    }
    unsup = {
        "id": "MYSTRAN_Validation/decks/shell.bdf",
        "status": "FAIL_CLOSED_UNSUPPORTED_PHYSICS",
    }

    records = [standard_pass, mpc_pass, no_ref_pass, exp_sing, parse_err, unsup]
    gate = compare_against_baseline(records, {"results": records}, mode="full")
    assert gate["gate_passed"] is True
    assert gate["golden_summary"] == {
        GOLDEN_STATUS_EXACT: 2,
        GOLDEN_STATUS_PARTIAL_COVERAGE: 0,
        GOLDEN_STATUS_MISMATCH: 0,
        GOLDEN_STATUS_UNMATCHED: 0,
        GOLDEN_STATUS_NO_REF: 1,
    }
    assert gate["negative_tests"] == {
        "baseline_expected_singular_fail": 1,
        "current_expected_singular_fail": 1,
        "baseline_parse_error": 1,
        "current_parse_error": 1,
    }

    # Changing EXPECTED_SINGULAR_FAIL to PASS_SOLVE must fail the gate
    broken_sing = list(records)
    broken_sing[3] = dict(exp_sing, status="PASS_SOLVE", max_eq_force_error=0.0)
    gate_sing = compare_against_baseline(broken_sing, {"results": records}, mode="full")
    assert gate_sing["gate_passed"] is False
    assert any(r["prev_status"] == "EXPECTED_SINGULAR_FAIL" for r in gate_sing["status_regressions"])


def test_real_corpus_3digit_f06_parses_all_8_nodes_if_present() -> None:
    real_f06 = (
        SCRIPTS_DIR.parent
        / "docs/ignore/open_bdf_corpus/repos/MYSTRAN_Validation/reference_mystran/vic/6/"
        "NAS S30 3 digit exponent 1.F06"
    )
    if not real_f06.is_file():
        pytest.skip("Local private corpus not present")
    parsed = parse_f06_displacements(real_f06)
    assert 1 in parsed
    assert sorted(parsed[1].keys()) == [1, 2, 3, 4, 5, 6, 7, 8]
    assert parsed[1][3][1][0] == pytest.approx(7.517151e-106, rel=1e-12)
    assert parsed[1][3][1][1] == pytest.approx(5.0e-70, rel=1e-12)
    assert parsed[1][4][1][0] == pytest.approx(-2.004574e-105, rel=1e-12)
    assert math.isfinite(parsed[1][8][1][2])
