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
    GOLDEN_STATUS_L3_ENGINEERING,
    GOLDEN_STATUS_MISMATCH,
    GOLDEN_STATUS_NO_DISP_IN_REF,
    GOLDEN_STATUS_NO_EIGEN_IN_REF,
    GOLDEN_STATUS_NO_REF,
    GOLDEN_STATUS_PARTIAL_COVERAGE,
    GOLDEN_STATUS_UNMATCHED,
    classify_golden_check,
    compare_against_baseline,
    compare_displacement_tables,
    compare_eigenvalues,
    make_no_ref_check,
    parse_f06_displacements,
    parse_f06_displacements_text,
    parse_f06_eigenvalues,
    parse_f06_eigenvalues_text,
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
        GOLDEN_STATUS_L3_ENGINEERING: 0,
        GOLDEN_STATUS_PARTIAL_COVERAGE: 0,
        GOLDEN_STATUS_MISMATCH: 0,
        GOLDEN_STATUS_UNMATCHED: 0,
        GOLDEN_STATUS_NO_DISP_IN_REF: 0,
        GOLDEN_STATUS_NO_EIGEN_IN_REF: 0,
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


# ---------------------------------------------------------------------------
# 6. F06 Real Eigenvalue Parsing (MYSTRAN & MSC SOL 103 / SOL 105)
# ---------------------------------------------------------------------------

SYNTHETIC_MYSTRAN_MODAL_F06 = """\
ECHO: SUBCASE 99
                                            R E A L   E I G E N V A L U E S
    MODE  EXTRACTION      EIGENVALUE           RADIANS              CYCLES            GENERALIZED         GENERALIZED
   NUMBER   ORDER                                                                        MASS              STIFFNESS

        1       1       -2.808731-105*       5.299746E-53        8.434808-106        1.000000E+00       -2.808731-105
        2       2        1.881872E-11        4.338055E-06        6.904230E-07        1.000000E+00        1.881872E-11
        3       3        1.379829E+05        3.714605E+02        5.911978E+01        1.000000E+00        1.379829E+05
        4       4        8.892320E+05        9.429910E+02        1.500817E+02        1.000000E+00        8.892320E+05

 *INFORMATION: ASTERISK INDICATES        1 NEGATIVE EIGENVALUES.
 >> LINK  5 END
"""

SYNTHETIC_MSC_MULTISUBCASE_BUCKLING_F06 = """\
1    MSC.NASTRAN JOB                                                        PAGE    16
0                                                                           SUBCASE 3
                                              R E A L   E I G E N V A L U E S
   MODE    EXTRACTION      EIGENVALUE            RADIANS             CYCLES            GENERALIZED         GENERALIZED
    NO.       ORDER                                                                       MASS              STIFFNESS
        1         1        3.253166E+07        5.703653E+03        9.077646E+02        2.942814E-03        9.573463E+04
        2         2       -5.242295E+07        7.240369E+03        1.152341E+03       -9.260720E-03        4.854743E+05
1    MSC.NASTRAN JOB                                                        PAGE    26
0                                                                           SUBCASE 4
                                              R E A L   E I G E N V A L U E S
   MODE    EXTRACTION      EIGENVALUE            RADIANS             CYCLES            GENERALIZED         GENERALIZED
    NO.       ORDER                                                                       MASS              STIFFNESS
        1         1        1.084389E+07        3.293006E+03        5.240982E+02        1.000000E+00        1.084389E+07
"""

SYNTHETIC_MYSTRAN_BUCKLING_F06 = """\
 OUTPUT FOR SUBCASE        2


                                            R E A L   E I G E N V A L U E S
                                      (subcase       2 buckling load factors)

                                         MODE  EXTRACTION      EIGENVALUE
                                        NUMBER   ORDER

                                             1       1        1.714351E-03
                                             2       2        1.714351E-03

 >> LINK  4 END
 OUTPUT FOR SUBCASE        4


                                            R E A L   E I G E N V A L U E S
                                      (subcase       4 buckling load factors)

                                         MODE  EXTRACTION      EIGENVALUE
                                        NUMBER   ORDER

                                             1       1        5.714503-104

 >> LINK  4 END
"""


def test_parse_f06_eigenvalues_mystran_modal_omitted_e_and_negative_asterisk(
    tmp_path: Path,
) -> None:
    f06_file = tmp_path / "modal.F06"
    f06_file.write_text(SYNTHETIC_MYSTRAN_MODAL_F06, encoding="latin-1")

    parsed = parse_f06_eigenvalues(f06_file)
    # ECHO: SUBCASE 99 must be ignored; defaults to subcase 1
    assert list(parsed.keys()) == [1]
    rows = parsed[1]
    assert len(rows) == 4

    # Mode 1 has trailing '*' and 3-digit omitted-E exponents
    assert rows[0][0] == 1
    assert rows[0][1] == pytest.approx(-2.808731e-105, rel=1e-12)
    assert rows[0][2] == pytest.approx(5.299746e-53, rel=1e-12)
    assert rows[0][3] == pytest.approx(8.434808e-106, rel=1e-12)

    assert rows[1][0] == 2
    assert rows[1][3] == pytest.approx(6.904230e-07, rel=1e-12)
    assert rows[2][0] == 3
    assert rows[2][3] == pytest.approx(59.11978, rel=1e-12)
    assert rows[3][0] == 4
    assert rows[3][3] == pytest.approx(150.0817, rel=1e-12)


def test_parse_f06_eigenvalues_msc_and_mystran_multisubcase_sol105() -> None:
    msc = parse_f06_eigenvalues_text(SYNTHETIC_MSC_MULTISUBCASE_BUCKLING_F06)
    assert sorted(msc.keys()) == [3, 4]
    assert len(msc[3]) == 2
    assert msc[3][0][1] == pytest.approx(3.253166e7, rel=1e-12)
    assert msc[3][1][1] == pytest.approx(-5.242295e7, rel=1e-12)
    assert msc[3][1][3] == pytest.approx(1.152341e3, rel=1e-12)
    assert len(msc[4]) == 1
    assert msc[4][0][1] == pytest.approx(1.084389e7, rel=1e-12)

    mystran = parse_f06_eigenvalues_text(SYNTHETIC_MYSTRAN_BUCKLING_F06)
    assert sorted(mystran.keys()) == [2, 4]
    assert len(mystran[2]) == 2
    assert mystran[2][0] == (1, pytest.approx(1.714351e-3, rel=1e-12), None, None)
    assert mystran[4][0][0] == 1
    assert mystran[4][0][1] == pytest.approx(5.714503e-104, rel=1e-12)
    assert mystran[4][0][2] is None
    assert mystran[4][0][3] is None


def test_parse_f06_eigenvalues_multipage_continuation() -> None:
    text = """\
0                                                                           SUBCASE 1
                                              R E A L   E I G E N V A L U E S
   MODE    EXTRACTION      EIGENVALUE            RADIANS             CYCLES            GENERALIZED         GENERALIZED
    NO.       ORDER                                                                       MASS              STIFFNESS
        1         1        1.000000E+02        1.000000E+01        1.591549E+00        1.000000E+00        1.000000E+02
        2         2        4.000000E+02        2.000000E+01        3.183099E+00        1.000000E+00        4.000000E+02
1    MSC.NASTRAN JOB                                                        PAGE     2
0                                                                           SUBCASE 1
                                              R E A L   E I G E N V A L U E S
   MODE    EXTRACTION      EIGENVALUE            RADIANS             CYCLES            GENERALIZED         GENERALIZED
    NO.       ORDER                                                                       MASS              STIFFNESS
        3         3        9.000000E+02        3.000000E+01        4.774648E+00        1.000000E+00        9.000000E+02
"""
    parsed = parse_f06_eigenvalues_text(text)
    assert list(parsed.keys()) == [1]
    assert [r[0] for r in parsed[1]] == [1, 2, 3]
    assert parsed[1][2][3] == pytest.approx(4.774648, rel=1e-12)


# ---------------------------------------------------------------------------
# 7. Eigenvalue Comparison & NO_DISP_IN_REF / NO_EIGEN_IN_REF Distinction
# ---------------------------------------------------------------------------

def test_compare_eigenvalues_exact_and_rigid_body_zero_modes() -> None:
    ref = parse_f06_eigenvalues_text(SYNTHETIC_MYSTRAN_MODAL_F06)
    # Modes 1 & 2 are rigid-body zero modes (|ref_hz| < 1e-3); computed ~0.0 and 5e-4 Hz <= 1e-2 Hz
    computed = {1: [0.0, 5.0e-4, 59.11978, 150.0817]}
    res = compare_eigenvalues(computed, ref, quantity="cycles_hz", ref_path="modal.F06")
    assert res["status"] == GOLDEN_STATUS_EXACT
    assert res["golden_status"] == GOLDEN_STATUS_EXACT
    assert res["matched_modes"] == 4
    assert res["expected_ref_modes"] == 4
    assert res["rigid_body_modes_checked"] == 2
    assert res["max_rigid_body_abs_err"] == pytest.approx(abs(5.0e-4 - 6.904230e-07), rel=1e-6)
    assert res["max_rel_err"] <= 1e-4
    assert classify_golden_check(res) == GOLDEN_STATUS_EXACT

    # Rigid-body zero mode drifting to 0.05 Hz (> 1e-2 Hz) must fail as MISMATCH
    computed_bad_rb = {1: [0.05, 0.0, 59.11978, 150.0817]}
    res_bad_rb = compare_eigenvalues(computed_bad_rb, ref, quantity="cycles_hz", ref_path="modal.F06")
    assert res_bad_rb["status"] == GOLDEN_STATUS_MISMATCH
    assert res_bad_rb["golden_status"] == "rigid_body_mismatch"
    assert classify_golden_check(res_bad_rb) == GOLDEN_STATUS_MISMATCH


def test_compare_eigenvalues_l3_engineering_mismatch_partial_and_no_eigen() -> None:
    ref = {
        1: [
            (1, 100.0, 10.0, 10.0),
            (2, 400.0, 20.0, 20.0),
            (3, 900.0, 30.0, 30.0),
        ]
    }

    # 2% relative error -> L3_ENGINEERING
    res_l3 = compare_eigenvalues({1: [10.0, 20.4, 30.0]}, ref, quantity="cycles_hz")
    assert res_l3["status"] == GOLDEN_STATUS_L3_ENGINEERING
    assert res_l3["max_rel_err"] == pytest.approx(0.02, rel=1e-12)
    assert classify_golden_check(res_l3) == GOLDEN_STATUS_L3_ENGINEERING

    # 8% relative error -> MISMATCH
    res_mis = compare_eigenvalues({1: [10.0, 21.6, 30.0]}, ref, quantity="cycles_hz")
    assert res_mis["status"] == GOLDEN_STATUS_MISMATCH
    assert res_mis["max_rel_err"] == pytest.approx(0.08, rel=1e-12)
    assert classify_golden_check(res_mis) == GOLDEN_STATUS_MISMATCH

    # Only 2 of 3 modes computed -> PARTIAL_COVERAGE (rejected by regression gate!)
    res_part = compare_eigenvalues({1: [10.0, 20.0]}, ref, quantity="cycles_hz")
    assert res_part["status"] == GOLDEN_STATUS_PARTIAL_COVERAGE
    assert res_part["matched_modes"] == 2
    assert res_part["expected_ref_modes"] == 3
    assert classify_golden_check(res_part) == GOLDEN_STATUS_PARTIAL_COVERAGE

    base = [{"id": "modal_partial", "status": "FAIL_CLOSED_UNSUPPORTED_PHYSICS"}]
    cur = [{"id": "modal_partial", "status": "PASS_SOLVE", "golden_check": res_part}]
    gate = compare_against_baseline(cur, {"results": base})
    assert gate["gate_passed"] is False
    assert any(f["reason"] == "golden_partial_coverage" for f in gate["absolute_quality_failures"])

    # Empty reference F06 -> NO_EIGEN_IN_REF (not UNMATCHED)
    res_no_eig = compare_eigenvalues({1: [10.0, 20.0, 30.0]}, {}, quantity="cycles_hz")
    assert res_no_eig["status"] == GOLDEN_STATUS_NO_EIGEN_IN_REF
    assert classify_golden_check(res_no_eig) == GOLDEN_STATUS_NO_EIGEN_IN_REF

    # Missing subcase when reference has subcase 1 -> UNMATCHED (no silent fallback)
    res_miss_sc = compare_eigenvalues(
        {2: [10.0, 20.0, 30.0]}, ref, quantity="cycles_hz", requested_subcases=[2]
    )
    assert res_miss_sc["status"] == GOLDEN_STATUS_UNMATCHED
    assert res_miss_sc["golden_status"] == "missing_subcase"
    assert res_miss_sc["missing_subcases"] == [2]

    # Explicit preload_subcase_map resolves older MYSTRAN SOL 105 `(subcase 1 buckling load factors)`
    buck_ref = {1: [(1, 102.8085, None, None), (2, 925.3381, None, None)]}
    res_buck = compare_eigenvalues(
        {2: [102.808466, 925.33806]},
        buck_ref,
        quantity="eigenvalue",
        requested_subcases=[2],
        preload_subcase_map={2: 1},
    )
    assert res_buck["status"] == GOLDEN_STATUS_EXACT
    assert res_buck["matched_via_preload_subcase"] == {2: 1}


def test_no_disp_in_ref_distinguished_from_genuine_unmatched() -> None:
    computed = {1: {1: [0.0, 0.0, 0.0], 2: [1.0e-3, 0.0, 0.0]}}
    # Empty reference displacement table (e.g. ESE-only OP2 or MYSTRAN error F06) -> NO_DISP_IN_REF
    res_empty = compare_displacement_tables(
        computed, {}, requested_subcases=[1], model_nodes=2, ref_kind="op2", ref_path="cantilever_ese.op2"
    )
    assert res_empty["status"] == GOLDEN_STATUS_NO_DISP_IN_REF
    assert res_empty["golden_status"] == "no_disp_table"
    assert classify_golden_check(res_empty) == GOLDEN_STATUS_NO_DISP_IN_REF

    # Reference with subcase 1 when subcase 2 is requested -> genuine UNMATCHED
    ref_sc1 = {1: {1: [0.0, 0.0, 0.0], 2: [1.0e-3, 0.0, 0.0]}}
    res_unm = compare_displacement_tables(
        {2: computed[1]}, ref_sc1, requested_subcases=[2], model_nodes=2
    )
    assert res_unm["status"] == GOLDEN_STATUS_UNMATCHED
    assert classify_golden_check(res_unm) == GOLDEN_STATUS_UNMATCHED

    # A PASS_SOLVE deck with NO_DISP_IN_REF does NOT fail absolute quality gate
    base = [{"id": "cantilever_ese", "status": "FAIL_CLOSED_UNSUPPORTED_PHYSICS"}]
    cur = [{
        "id": "cantilever_ese",
        "status": "PASS_SOLVE",
        "max_backward_error": 1e-16,
        "max_eq_force_error": 1e-15,
        "max_eq_moment_error": 1e-15,
        "golden_check": res_empty,
    }]
    gate = compare_against_baseline(cur, {"results": base})
    assert gate["gate_passed"] is True
    assert gate["golden_summary"][GOLDEN_STATUS_NO_DISP_IN_REF] == 1


def test_real_corpus_eigenvalue_f06s_if_present() -> None:
    mystran_buck = (
        SCRIPTS_DIR.parent
        / "docs/ignore/open_bdf_corpus/repos/MYSTRAN_Validation/reference_mystran/vic/2/"
        "NAS B30 beam thermal stress.F06"
    )
    mystran_modal = (
        SCRIPTS_DIR.parent
        / "docs/ignore/open_bdf_corpus/repos/MYSTRAN_Validation/reference_mystran/Benchmark/"
        "EB-BAR-FF-LANCZOS-MODE-2-DPB.F06"
    )
    if not mystran_buck.is_file() or not mystran_modal.is_file():
        pytest.skip("Local private corpus not present")

    buck = parse_f06_eigenvalues(mystran_buck)
    assert list(buck.keys()) == [2]
    assert len(buck[2]) == 2
    assert buck[2][0][1] == pytest.approx(1.714351e-3, rel=1e-12)
    assert buck[2][0][3] is None

    modal = parse_f06_eigenvalues(mystran_modal)
    assert list(modal.keys()) == [1]
    assert len(modal[1]) == 5
    # Mode 1 has MYSTRAN negative-eigenvalue trailing '*'
    assert modal[1][0][1] == pytest.approx(-2.808731e-11, rel=1e-12)
    assert modal[1][0][3] == pytest.approx(8.434808e-7, rel=1e-12)
    assert modal[1][2][3] == pytest.approx(59.11978, rel=1e-12)


@pytest.mark.parametrize("sol", [101, 103, 105, 106, 108, 109, 111, 112])
def test_cli_contracts_bind_the_right_measurements(sol):
    from bdf_gate import summarize_cli_result, evaluate_pass_solve_quality
    row = dict(subcase_id=1, max_displacement=2., backward_error=1e-12,
               equilibrium_force_error=1e-13, equilibrium_moment_error=1e-14,
               max_eigen_residual=1e-9, max_orthogonality_error=1e-9,
               max_backward_error=1e-11, peak_displacement_mag=4., peak_displacement=5.,
               frequencies_hz=[0., 10.], modal_frequencies_hz=[150., 250.])
    payload = dict(sol_type=f"SOL {sol}", subcases=[row])
    if sol == 106:
        payload = dict(sol_type="SOL 106", max_displacement=1000., max_kappa=.01,
                       equilibrium_force_error=1e-15, final_load_factor=1., executed_steps=[1, 2])
    normalized = summarize_cli_result(payload)
    assert not evaluate_pass_solve_quality(normalized)
    if sol == 106:
        assert normalized["max_displacement"] == 1000.
        assert normalized["subcases"][0]["subcase_id"] == 2
    elif sol in [108, 111]:
        assert normalized["max_displacement"] == 4.
        assert normalized["max_backward_error"] == 1e-11
    elif sol in [109, 112]:
        assert normalized["max_displacement"] == 5.
    assert evaluate_pass_solve_quality(dict(sol_type=f"SOL {sol}"))
    with pytest.raises(ValueError):
        summarize_cli_result(dict(sol_type=f"SOL {sol}", subcases=[{}]))


def test_large_finite_eigen_errors_fail_quality_gate():
    from bdf_gate import evaluate_pass_solve_quality
    bad = dict(sol_type="SOL 103", max_eigen_residual=1., max_orthogonality_error=2.)
    assert len(evaluate_pass_solve_quality(bad)) == 2


def test_complex_response_requires_matching_nodes_frequencies_subcases_and_phase():
    from frequency_gate import compare_frequency_tables

    u = [1, 2, 3, 4, 5, 6]
    ref = {1: {0.0: {7: u}, 12.0: {7: u}}}

    def check(data):
        return compare_frequency_tables(data, ref, model_nodes=1, ref_path="demo.op2")

    assert check(ref)["status"] == GOLDEN_STATUS_EXACT
    assert check(ref)["matched_nodes"] == 2
    assert check({2: ref[1]})["status"] == GOLDEN_STATUS_UNMATCHED
    assert check({1: {0: {7: u}}})["status"] == GOLDEN_STATUS_UNMATCHED
    assert check({1: {0: {7: u}, 13: {7: u}}})["status"] == GOLDEN_STATUS_UNMATCHED
    assert check({1: {0: {7: u}, 12: {8: u}}})["status"] == GOLDEN_STATUS_UNMATCHED
    shifted = {1: {0: {7: u}, 12: {7: [1, 2, 3, -4, -5, -6]}}}
    assert check(shifted)["status"] == GOLDEN_STATUS_MISMATCH
