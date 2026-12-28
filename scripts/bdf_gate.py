#!/usr/bin/env python3
"""Canonical pure-Python (stdlib-only) BDF golden parser & zero-regression gate.

Implements:
- Fortran float & F06 displacement and real eigenvalue table parsing (including
  omitted-`E` 3-digit exponents such as `7.517151-106`, `-2.004574-105`,
  `1.234+102`, and MYSTRAN negative-eigenvalue `*` markers).
- Multi-subcase OP2 OUGV1/OUG1 displacement table parsing.
- Strict per-subcase & node/mode-coverage golden comparison with explicit
  category reporting (`EXACT`, `L3_ENGINEERING`, `PARTIAL_COVERAGE`,
  `MISMATCH`, `UNMATCHED`, `NO_DISP_IN_REF`, `NO_EIGEN_IN_REF`, `NO_REF`)
  and no silent fallback when a requested subcase is missing.
- Absolute quality gate on every `PASS_SOLVE` deck (both existing and newly
  unlocked), lost-reference / coverage-drop detection, and mode-aware expected
  ID-set completeness checks (`mode="full"` and `mode="subset"`).
"""
from __future__ import annotations

import math
import re
import struct
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Canonical Golden Status Categories & Default Thresholds
# ---------------------------------------------------------------------------

GOLDEN_STATUS_EXACT = "EXACT"
GOLDEN_STATUS_L3_ENGINEERING = "L3_ENGINEERING"
GOLDEN_STATUS_PARTIAL_COVERAGE = "PARTIAL_COVERAGE"
GOLDEN_STATUS_MISMATCH = "MISMATCH"
GOLDEN_STATUS_UNMATCHED = "UNMATCHED"
GOLDEN_STATUS_NO_DISP_IN_REF = "NO_DISP_IN_REF"
GOLDEN_STATUS_NO_EIGEN_IN_REF = "NO_EIGEN_IN_REF"
GOLDEN_STATUS_NO_REF = "NO_REF"

GOLDEN_CATEGORIES: tuple[str, ...] = (
    GOLDEN_STATUS_EXACT,
    GOLDEN_STATUS_L3_ENGINEERING,
    GOLDEN_STATUS_PARTIAL_COVERAGE,
    GOLDEN_STATUS_MISMATCH,
    GOLDEN_STATUS_UNMATCHED,
    GOLDEN_STATUS_NO_DISP_IN_REF,
    GOLDEN_STATUS_NO_EIGEN_IN_REF,
    GOLDEN_STATUS_NO_REF,
)

DEFAULT_MAX_BACKWARD_ERROR_TOL = 1e-6
DEFAULT_MAX_EQ_FORCE_ERROR_TOL = 1e-4
DEFAULT_MAX_EQ_MOMENT_ERROR_TOL = 1e-4
DEFAULT_EQ_ABS_TOL = 1e-6
DEFAULT_EQ_REL_FACTOR = 10.0
DEFAULT_GOLDEN_ABS_TOL = 1e-4
DEFAULT_GOLDEN_REL_FACTOR = 5.0
DEFAULT_EIGEN_EXACT_TOL = 1e-4
DEFAULT_EIGEN_L3_TOL = 0.05
DEFAULT_RIGID_BODY_REF_TOL_HZ = 1e-3
DEFAULT_RIGID_BODY_ABS_TOL_HZ = 1e-2

# ---------------------------------------------------------------------------
# Fortran Float & F06 / OP2 Displacement Parsers
# ---------------------------------------------------------------------------

_OMITTED_E_RE = re.compile(r"^([+-]?(?:\d+\.\d*|\.\d+))([+-]\d{2,3})$")
_FORTRAN_FLOAT_PAT = r"([+-]?(?:\d+\.\d*|\.\d+)(?:(?:[EeDd][+-]?\d+)|(?:[+-]\d{2,3}))?)"

_MYSTRAN_DISP_ROW_RE = re.compile(
    rf"^\s*(\d+)\s+(\d+)\s+"
    rf"{_FORTRAN_FLOAT_PAT}\s+{_FORTRAN_FLOAT_PAT}\s+{_FORTRAN_FLOAT_PAT}\s+"
    rf"{_FORTRAN_FLOAT_PAT}\s+{_FORTRAN_FLOAT_PAT}\s+{_FORTRAN_FLOAT_PAT}\s*$"
)
_MSC_DISP_ROW_RE = re.compile(
    rf"^\s*(?:0\s+)?(\d+)\s+G\s+"
    rf"{_FORTRAN_FLOAT_PAT}\s+{_FORTRAN_FLOAT_PAT}\s+{_FORTRAN_FLOAT_PAT}\s+"
    rf"{_FORTRAN_FLOAT_PAT}\s+{_FORTRAN_FLOAT_PAT}\s+{_FORTRAN_FLOAT_PAT}\s*$"
)
_SUBCASE_RE = re.compile(r"(?:OUTPUT\s+FOR\s+SUBCASE|\bSUBCASE)\s+(\d+)")
_DISP_END_TOKENS = (
    "-------------",
    "MAX*",
    ">> LINK",
    "S T R E S S",
    "F O R C E S",
    "L O A D",
)

_EIGEN_HEADER_RE = re.compile(r"R\s+E\s+A\s+L\s+E\s+I\s+G\s+E\s+N\s+V\s+A\s+L\s+U\s+E\s+S")
_BUCKLING_SUBCASE_RE = re.compile(r"\(\s*subcase\s+(\d+)\s+buckling\b", re.IGNORECASE)
_EIGEN_7_ROW_RE = re.compile(
    rf"^\s*(\d+)\s+(\d+)\s+{_FORTRAN_FLOAT_PAT}\*?\s+"
    rf"{_FORTRAN_FLOAT_PAT}\s+{_FORTRAN_FLOAT_PAT}\s+"
    rf"{_FORTRAN_FLOAT_PAT}\s+{_FORTRAN_FLOAT_PAT}\s*$"
)
_EIGEN_6_ROW_RE = re.compile(
    rf"^\s*(\d+)\s+{_FORTRAN_FLOAT_PAT}\*?\s+"
    rf"{_FORTRAN_FLOAT_PAT}\s+{_FORTRAN_FLOAT_PAT}\s+"
    rf"{_FORTRAN_FLOAT_PAT}\s+{_FORTRAN_FLOAT_PAT}\s*$"
)
_EIGEN_3_ROW_RE = re.compile(
    rf"^\s*(\d+)\s+(\d+)\s+{_FORTRAN_FLOAT_PAT}\*?\s*$"
)


def parse_fortran_float(token: str) -> float:
    """Parse standard and Fortran omitted-`E` exponent floats (e.g. `7.517151-106`)."""
    cleaned = token.strip().replace("D", "E").replace("d", "e")
    normalized = _OMITTED_E_RE.sub(r"\1E\2", cleaned)
    return float(normalized)


def parse_f06_displacements_text(
    text: str,
) -> dict[int, dict[int, tuple[int, list[float]]]]:
    """Parse MYSTRAN, MSC/NX Nastran, or NASTRAN-95 F06 displacement text."""
    results: dict[int, dict[int, tuple[int, list[float]]]] = {}
    cur_sc = 1
    in_disp = False

    for line in text.splitlines():
        m_sc = _SUBCASE_RE.search(line)
        if m_sc and "SUBCASE" in line:
            cur_sc = int(m_sc.group(1))
            in_disp = False
            continue
        if "D I S P L A C E M E N T" in line or "D I S P L A C E M E N T S" in line:
            in_disp = True
            results.setdefault(cur_sc, {})
            continue
        if in_disp:
            if any(tok in line for tok in _DISP_END_TOKENS):
                if results.get(cur_sc):
                    in_disp = False
                continue
            m = _MYSTRAN_DISP_ROW_RE.match(line)
            if m:
                gid = int(m.group(1))
                cid = int(m.group(2))
                vals = [parse_fortran_float(m.group(k)) for k in range(3, 9)]
                results.setdefault(cur_sc, {})[gid] = (cid, vals)
                continue
            m2 = _MSC_DISP_ROW_RE.match(line)
            if m2:
                gid = int(m2.group(1))
                vals = [parse_fortran_float(m2.group(k)) for k in range(2, 8)]
                results.setdefault(cur_sc, {})[gid] = (0, vals)
                continue

    return {sc: nodes for sc, nodes in results.items() if nodes}


def parse_f06_displacements(
    f06_path: Path | str,
) -> dict[int, dict[int, tuple[int, list[float]]]]:
    """Parse MYSTRAN, MSC/NX Nastran, or NASTRAN-95 F06/out displacement tables."""
    path = Path(f06_path)
    text = path.read_text(encoding="latin-1", errors="replace")
    return parse_f06_displacements_text(text)


def parse_f06_eigenvalues_text(
    text: str,
) -> dict[int, list[tuple[int, float, float | None, float | None]]]:
    """Parse MYSTRAN, MSC/NX Nastran, NASTRAN-95, or CoFE F06 `REAL EIGENVALUES` tables.

    Returns a mapping `subcase_id -> [(mode_no, eigenvalue, radians, cycles_hz), ...]`.
    For MYSTRAN 3-column SOL 105 buckling tables (which omit RADIANS and CYCLES),
    `radians` and `cycles_hz` are `None`. Handles Fortran 3-digit omitted-`E`
    exponents, MYSTRAN negative-eigenvalue `*` markers, multi-page table
    continuations, and multi-subcase SOL 105 outputs.
    """
    results: dict[int, list[tuple[int, float, float | None, float | None]]] = {}
    cur_sc = 1
    in_eigen = False
    block: list[tuple[int, float, float | None, float | None]] = []

    def flush_block() -> None:
        nonlocal block
        if not block:
            return
        prev = results.get(cur_sc)
        if not prev:
            results[cur_sc] = list(block)
        elif block[0][0] > prev[-1][0]:
            # Multi-page continuation of the same subcase eigenvalue table
            prev.extend(block)
        else:
            # Post-augmentation replacement table starting back at mode 1
            results[cur_sc] = list(block)
        block = []

    for line in text.splitlines():
        if line.lstrip().startswith("ECHO:"):
            continue
        if in_eigen:
            m_buck_sc = _BUCKLING_SUBCASE_RE.search(line)
            if m_buck_sc and not block:
                cur_sc = int(m_buck_sc.group(1))
                continue
            m7 = _EIGEN_7_ROW_RE.match(line)
            if m7:
                block.append((
                    int(m7.group(1)),
                    parse_fortran_float(m7.group(3)),
                    parse_fortran_float(m7.group(4)),
                    parse_fortran_float(m7.group(5)),
                ))
                continue
            m6 = _EIGEN_6_ROW_RE.match(line)
            if m6:
                block.append((
                    int(m6.group(1)),
                    parse_fortran_float(m6.group(2)),
                    parse_fortran_float(m6.group(3)),
                    parse_fortran_float(m6.group(4)),
                ))
                continue
            m3 = _EIGEN_3_ROW_RE.match(line)
            if m3:
                block.append((
                    int(m3.group(1)),
                    parse_fortran_float(m3.group(3)),
                    None,
                    None,
                ))
                continue
            if block and line.strip():
                flush_block()
                in_eigen = False
                # Fall through so a new SUBCASE or header on this line is processed

        m_sc = _SUBCASE_RE.search(line)
        if m_sc and "SUBCASE" in line:
            flush_block()
            in_eigen = False
            cur_sc = int(m_sc.group(1))
            continue
        if _EIGEN_HEADER_RE.search(line):
            flush_block()
            in_eigen = True
            continue

    flush_block()
    return {sc: rows for sc, rows in results.items() if rows}


def parse_f06_eigenvalues(
    f06_path: Path | str,
) -> dict[int, list[tuple[int, float, float | None, float | None]]]:
    """Parse MYSTRAN, MSC/NX Nastran, NASTRAN-95, or CoFE F06/out eigenvalue tables."""
    path = Path(f06_path)
    text = path.read_text(encoding="latin-1", errors="replace")
    return parse_f06_eigenvalues_text(text)


def _is_git_lfs_pointer(raw: bytes) -> bool:
    return raw[:64].startswith(b"version https://git-lfs.github.com/spec/v1")


def parse_op2_oug_bytes(
    data: bytes,
    expected_nodes: int = 0,
) -> dict[int, dict[int, list[float]]]:
    """Extract all subcases from an OP2 OUGV1/OUG1 displacement table (float32)."""
    if not data or _is_git_lfs_pointer(data):
        return {}
    pos = 0
    recs: list[bytes] = []
    n_bytes = len(data)
    while pos + 8 <= n_bytes:
        (rec_len,) = struct.unpack_from("<i", data, pos)
        if rec_len < 0 or pos + 8 + rec_len > n_bytes:
            break
        recs.append(data[pos + 4 : pos + 4 + rec_len])
        pos += 8 + rec_len

    out: dict[int, dict[int, list[float]]] = {}
    in_oug = False
    cur_sc: int | None = None

    for rec in recs:
        if len(rec) == 8 and (rec.startswith(b"OUGV1") or rec.startswith(b"OUG1")):
            in_oug = True
            cur_sc = None
            continue
        if not in_oug:
            continue
        if len(rec) == 8 and rec[:1] == b"O" and not (
            rec.startswith(b"OUGV1") or rec.startswith(b"OUG1")
        ):
            in_oug = False
            cur_sc = None
            continue
        if len(rec) == 584:
            ints = struct.unpack_from("<146i", rec, 0)
            # In MSC/NX Nastran OUG 146-word header, word 4 (index 3) is isubcase.
            if ints[3] > 0:
                cur_sc = int(ints[3])
            continue

        matches_expected = expected_nodes > 0 and len(rec) == expected_nodes * 32
        matches_generic = (
            expected_nodes <= 0 and cur_sc is not None and len(rec) >= 32 and len(rec) % 32 == 0
        )
        if matches_expected or matches_generic:
            n_rows = len(rec) // 32
            sc_nodes: dict[int, list[float]] = {}
            valid_rows = True
            for k in range(n_rows):
                ek, gtype, t1, t2, t3, r1, r2, r3 = struct.unpack_from("<ii6f", rec, k * 32)
                if ek <= 0 or gtype not in (1, 2):
                    valid_rows = False
                    break
                sc_nodes[ek // 10] = [
                    float(t1),
                    float(t2),
                    float(t3),
                    float(r1),
                    float(r2),
                    float(r3),
                ]
            if valid_rows and sc_nodes:
                sc_id = cur_sc if cur_sc is not None else (len(out) + 1)
                out[sc_id] = sc_nodes

    return out


def parse_op2_oug(
    op2_path: Path | str,
    expected_nodes: int = 0,
) -> dict[int, dict[int, list[float]]]:
    """Parse all subcases of an OP2 OUGV1/OUG1 displacement file."""
    return parse_op2_oug_bytes(Path(op2_path).read_bytes(), expected_nodes=expected_nodes)


# ---------------------------------------------------------------------------
# Strict Golden Comparison & Coverage Reporting
# ---------------------------------------------------------------------------

def make_no_ref_check() -> dict[str, Any]:
    """Canonical golden_check record for a deck with no sibling reference file."""
    return {
        "status": GOLDEN_STATUS_NO_REF,
        "golden_status": GOLDEN_STATUS_NO_REF,
        "matched_nodes": 0,
        "expected_ref_nodes": 0,
    }


def _extract_disp_vec(entry: Any, components: int) -> list[float]:
    """Normalize either `(cid, [t1..r3])` or `[t1..r3]` into a float vector."""
    if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[1], Sequence):
        vec = entry[1]
    else:
        vec = entry
    return [float(vec[i]) for i in range(components)]


def compare_displacement_tables(
    computed_by_subcase: Mapping[int, Mapping[int, Sequence[float]]],
    reference_by_subcase: Mapping[int, Mapping[int, Any]],
    *,
    requested_subcases: Sequence[int] | None = None,
    expected_node_ids: Collection[int] | None = None,
    model_nodes: int | None = None,
    golden_abs_tol: float = DEFAULT_GOLDEN_ABS_TOL,
    l2_rel_tol: float | None = None,
    components: int = 3,
    ref_kind: str = "f06",
    ref_path: str = "",
    mode: str = "node_by_node",
) -> dict[str, Any]:
    """Compare computed vs reference displacements strictly per subcase & node set.

    Never silently falls back to subcase 1 when a requested subcase is missing
    from `reference_by_subcase`. Categorizes every check explicitly into:
    `EXACT`, `PARTIAL_COVERAGE`, `MISMATCH`, `UNMATCHED`, or `NO_REF`.
    """
    req_scs = (
        sorted({int(sc) for sc in requested_subcases})
        if requested_subcases is not None
        else sorted(int(sc) for sc in computed_by_subcase.keys())
    )
    if not req_scs:
        return {
            "mode": mode,
            "ref_kind": ref_kind,
            "ref_path": ref_path,
            "status": GOLDEN_STATUS_UNMATCHED,
            "golden_status": "no_requested_subcases",
            "requested_subcases": [],
            "matched_subcases": [],
            "missing_subcases": [],
            "matched_nodes": 0,
            "expected_ref_nodes": 0,
            "model_nodes": int(model_nodes or 0),
        }

    if not reference_by_subcase:
        return {
            "mode": mode,
            "ref_kind": ref_kind,
            "ref_path": ref_path,
            "status": GOLDEN_STATUS_NO_DISP_IN_REF,
            "golden_status": "no_disp_table",
            "requested_subcases": req_scs,
            "matched_subcases": [],
            "missing_subcases": list(req_scs),
            "matched_nodes": 0,
            "expected_ref_nodes": 0,
            "model_nodes": int(model_nodes or 0),
        }

    missing_ref_subcases = [sc for sc in req_scs if sc not in reference_by_subcase]
    matched_subcases = [sc for sc in req_scs if sc in reference_by_subcase]
    if missing_ref_subcases:
        expected_ref = sum(len(reference_by_subcase[sc]) for sc in matched_subcases)
        return {
            "mode": mode,
            "ref_kind": ref_kind,
            "ref_path": ref_path,
            "status": GOLDEN_STATUS_UNMATCHED,
            "golden_status": "missing_subcase",
            "requested_subcases": req_scs,
            "matched_subcases": matched_subcases,
            "missing_subcases": missing_ref_subcases,
            "matched_nodes": 0,
            "expected_ref_nodes": expected_ref,
            "model_nodes": int(model_nodes or 0),
        }

    missing_comp_subcases = [sc for sc in req_scs if sc not in computed_by_subcase]
    if missing_comp_subcases:
        expected_ref = sum(len(reference_by_subcase[sc]) for sc in req_scs)
        return {
            "mode": mode,
            "ref_kind": ref_kind,
            "ref_path": ref_path,
            "status": GOLDEN_STATUS_UNMATCHED,
            "golden_status": "missing_computed_subcase",
            "requested_subcases": req_scs,
            "matched_subcases": [sc for sc in req_scs if sc in computed_by_subcase],
            "missing_subcases": missing_comp_subcases,
            "matched_nodes": 0,
            "expected_ref_nodes": expected_ref,
            "model_nodes": int(model_nodes or 0),
        }

    expected_node_set = (
        sorted({int(g) for g in expected_node_ids})
        if expected_node_ids is not None
        else None
    )

    max_abs = 0.0
    ref_max = 0.0
    sum_sq_err = 0.0
    sum_sq_ref = 0.0
    matched_nodes = 0
    expected_ref_nodes = 0
    missing_nodes = 0
    non_finite = False

    for sc_id in req_scs:
        comp_nodes = computed_by_subcase[sc_id]
        ref_nodes = reference_by_subcase[sc_id]
        if expected_node_set is not None:
            target_gids = expected_node_set
        else:
            target_gids = sorted(int(g) for g in ref_nodes.keys())
        expected_ref_nodes += len(target_gids)

        for gid in target_gids:
            if gid not in ref_nodes or gid not in comp_nodes:
                missing_nodes += 1
                continue
            c_vec = _extract_disp_vec(comp_nodes[gid], components)
            r_vec = _extract_disp_vec(ref_nodes[gid], components)
            if any((not math.isfinite(x)) for x in c_vec) or any(
                (not math.isfinite(x)) for x in r_vec
            ):
                non_finite = True
            else:
                for cv, rv in zip(c_vec, r_vec):
                    diff = abs(cv - rv)
                    if diff > max_abs:
                        max_abs = diff
                    ar = abs(rv)
                    if ar > ref_max:
                        ref_max = ar
                    sum_sq_err += diff * diff
                    sum_sq_ref += rv * rv
            matched_nodes += 1

    model_nodes_int = int(model_nodes or 0)
    expected_model_total = (
        model_nodes_int * len(req_scs)
        if (model_nodes_int > 0 and expected_node_set is None)
        else expected_ref_nodes
    )
    required_nodes = max(expected_ref_nodes, expected_model_total)

    if non_finite:
        max_rel = float("nan")
        l2_rel = float("nan")
        status = GOLDEN_STATUS_MISMATCH
        golden_status = "non_finite"
    elif matched_nodes == 0:
        max_rel = float("nan")
        l2_rel = float("nan")
        status = GOLDEN_STATUS_UNMATCHED
        golden_status = "zero_matched_nodes"
    else:
        max_rel = max_abs / ref_max if ref_max > 0.0 else max_abs
        l2_err = math.sqrt(sum_sq_err)
        l2_ref = math.sqrt(sum_sq_ref)
        l2_rel = l2_err / l2_ref if l2_ref > 0.0 else l2_err

        if matched_nodes < required_nodes:
            status = GOLDEN_STATUS_PARTIAL_COVERAGE
            golden_status = "partial_coverage"
        elif max_rel > golden_abs_tol or (
            l2_rel_tol is not None and l2_rel > l2_rel_tol
        ):
            status = GOLDEN_STATUS_MISMATCH
            golden_status = "mismatch"
        else:
            status = GOLDEN_STATUS_EXACT
            golden_status = GOLDEN_STATUS_EXACT

    out: dict[str, Any] = {
        "mode": mode,
        "ref_kind": ref_kind,
        "ref_path": ref_path,
        "status": status,
        "golden_status": golden_status,
        "requested_subcases": req_scs,
        "matched_subcases": matched_subcases,
        "missing_subcases": [],
        "matched_nodes": matched_nodes,
        "expected_ref_nodes": expected_ref_nodes,
        "model_nodes": model_nodes_int,
        "required_nodes": required_nodes,
        "missing_nodes": max(missing_nodes, max(required_nodes - matched_nodes, 0)),
        "coverage_ratio": (
            matched_nodes / required_nodes if required_nodes > 0 else 0.0
        ),
        "ref_max_disp": ref_max,
        "max_abs_err": max_abs,
    }
    if math.isfinite(max_rel):
        out["max_rel_err"] = max_rel
    else:
        out["max_rel_err"] = None
    if math.isfinite(l2_rel):
        out["l2_rel_err"] = l2_rel
    else:
        out["l2_rel_err"] = None
    return out


def compare_eigenvalues(
    computed_by_subcase: Mapping[int, Sequence[float]],
    reference_by_subcase: Mapping[int, Sequence[tuple[int, float, float | None, float | None]]],
    *,
    quantity: str = "cycles_hz",
    requested_subcases: Sequence[int] | None = None,
    preload_subcase_map: Mapping[int, int] | None = None,
    exact_tol: float = DEFAULT_EIGEN_EXACT_TOL,
    l3_tol: float = DEFAULT_EIGEN_L3_TOL,
    rigid_body_ref_tol: float = DEFAULT_RIGID_BODY_REF_TOL_HZ,
    rigid_body_abs_tol: float = DEFAULT_RIGID_BODY_ABS_TOL_HZ,
    ref_kind: str = "f06",
    ref_path: str = "",
    mode: str = "eigen_mode_by_mode",
) -> dict[str, Any]:
    """Compare computed SOL 103 frequencies (Hz) or SOL 105 buckling factors mode-by-mode.

    - `quantity="cycles_hz"` compares against column 4 (`cycles_hz`) of parsed F06 tuples;
      rigid-body zero modes (`|ref_hz| < rigid_body_ref_tol`, default `1e-3 Hz`) are
      compared by absolute error (`<= rigid_body_abs_tol`, default `1e-2 Hz`), while
      elastic modes are compared by relative error `|val - ref| / max(|ref|, 1e-12)`.
    - `quantity="eigenvalue"` compares against column 2 (`eigenvalue`) of parsed F06 tuples
      (e.g. SOL 105 buckling load factors) by relative error `|val - ref| / max(|ref|, 1e-12)`.
    - Never silently falls back to subcase 1 when a requested subcase is missing. For SOL 105
      decks where older MYSTRAN tagged the buckling table with the preload subcase ID, pass
      an explicit `preload_subcase_map={buckling_sc: preload_sc}`.
    - Classifies every result explicitly into `EXACT` (`<= exact_tol`), `L3_ENGINEERING`
      (`<= l3_tol`), `MISMATCH`, `PARTIAL_COVERAGE`, `NO_EIGEN_IN_REF`, or `UNMATCHED`.
    """
    if quantity not in ("cycles_hz", "eigenvalue"):
        raise ValueError(
            f"Unsupported eigenvalue quantity {quantity!r}; expected 'cycles_hz' or 'eigenvalue'"
        )

    req_scs = (
        sorted({int(sc) for sc in requested_subcases})
        if requested_subcases is not None
        else sorted(int(sc) for sc in computed_by_subcase.keys())
    )
    if not req_scs:
        return {
            "mode": mode,
            "quantity": quantity,
            "ref_kind": ref_kind,
            "ref_path": ref_path,
            "status": GOLDEN_STATUS_UNMATCHED,
            "golden_status": "no_requested_subcases",
            "requested_subcases": [],
            "matched_subcases": [],
            "missing_subcases": [],
            "matched_modes": 0,
            "expected_ref_modes": 0,
            "computed_modes": 0,
        }

    if not reference_by_subcase:
        return {
            "mode": mode,
            "quantity": quantity,
            "ref_kind": ref_kind,
            "ref_path": ref_path,
            "status": GOLDEN_STATUS_NO_EIGEN_IN_REF,
            "golden_status": "no_eigen_table",
            "requested_subcases": req_scs,
            "matched_subcases": [],
            "missing_subcases": list(req_scs),
            "matched_modes": 0,
            "expected_ref_modes": 0,
            "computed_modes": sum(len(computed_by_subcase.get(sc, ())) for sc in req_scs),
        }

    # Resolve subcases strictly: exact match first, then explicit preload_subcase_map if supplied
    resolved_ref_sc: dict[int, int] = {}
    used_ref_scs: set[int] = set()
    matched_via_preload: dict[int, int] = {}
    missing_ref_subcases: list[int] = []

    for sc in req_scs:
        if sc in reference_by_subcase:
            resolved_ref_sc[sc] = sc
            used_ref_scs.add(sc)

    for sc in req_scs:
        if sc in resolved_ref_sc:
            continue
        pre_sc = preload_subcase_map.get(sc) if preload_subcase_map else None
        if (
            pre_sc is not None
            and pre_sc in reference_by_subcase
            and pre_sc not in used_ref_scs
        ):
            resolved_ref_sc[sc] = pre_sc
            used_ref_scs.add(pre_sc)
            matched_via_preload[sc] = pre_sc
        else:
            missing_ref_subcases.append(sc)

    if missing_ref_subcases:
        matched_scs = [sc for sc in req_scs if sc in resolved_ref_sc]
        expected_ref = sum(len(reference_by_subcase[resolved_ref_sc[sc]]) for sc in matched_scs)
        return {
            "mode": mode,
            "quantity": quantity,
            "ref_kind": ref_kind,
            "ref_path": ref_path,
            "status": GOLDEN_STATUS_UNMATCHED,
            "golden_status": "missing_subcase",
            "requested_subcases": req_scs,
            "matched_subcases": matched_scs,
            "missing_subcases": missing_ref_subcases,
            "matched_modes": 0,
            "expected_ref_modes": expected_ref,
            "computed_modes": sum(len(computed_by_subcase.get(sc, ())) for sc in req_scs),
        }

    missing_comp_subcases = [sc for sc in req_scs if sc not in computed_by_subcase]
    if missing_comp_subcases:
        expected_ref = sum(len(reference_by_subcase[resolved_ref_sc[sc]]) for sc in req_scs)
        return {
            "mode": mode,
            "quantity": quantity,
            "ref_kind": ref_kind,
            "ref_path": ref_path,
            "status": GOLDEN_STATUS_UNMATCHED,
            "golden_status": "missing_computed_subcase",
            "requested_subcases": req_scs,
            "matched_subcases": [sc for sc in req_scs if sc in computed_by_subcase],
            "missing_subcases": missing_comp_subcases,
            "matched_modes": 0,
            "expected_ref_modes": expected_ref,
            "computed_modes": sum(len(computed_by_subcase.get(sc, ())) for sc in req_scs),
        }

    max_abs = 0.0
    max_rel = 0.0
    max_rb_abs = 0.0
    rigid_body_modes_checked = 0
    rigid_body_failed = False
    matched_modes = 0
    expected_ref_modes = 0
    computed_modes = 0
    non_finite = False
    worst_mode: dict[str, Any] | None = None
    worst_score = -1.0

    for sc_id in req_scs:
        ref_sc_id = resolved_ref_sc[sc_id]
        comp_vals = [float(x) for x in computed_by_subcase[sc_id]]
        ref_rows = list(reference_by_subcase[ref_sc_id])
        raw_ref_vals = [
            row[3] if quantity == "cycles_hz" else row[1]
            for row in ref_rows
        ]
        if any(v is None for v in raw_ref_vals):
            return {
                "mode": mode,
                "quantity": quantity,
                "ref_kind": ref_kind,
                "ref_path": ref_path,
                "status": GOLDEN_STATUS_NO_EIGEN_IN_REF,
                "golden_status": "missing_cycles_column",
                "requested_subcases": req_scs,
                "matched_subcases": [],
                "missing_subcases": list(req_scs),
                "matched_modes": 0,
                "expected_ref_modes": 0,
                "computed_modes": sum(len(computed_by_subcase.get(sc, ())) for sc in req_scs),
            }
        ref_vals = [float(v) for v in raw_ref_vals if v is not None]
        computed_modes += len(comp_vals)
        expected_ref_modes += len(ref_vals)
        n_pair = min(len(comp_vals), len(ref_vals))
        matched_modes += n_pair

        for k in range(n_pair):
            c_val = comp_vals[k]
            r_val = ref_vals[k]
            mode_no = int(ref_rows[k][0])
            if not (math.isfinite(c_val) and math.isfinite(r_val)):
                non_finite = True
                continue
            abs_err = abs(c_val - r_val)
            if abs_err > max_abs:
                max_abs = abs_err
            if quantity == "cycles_hz" and abs(r_val) < rigid_body_ref_tol:
                rigid_body_modes_checked += 1
                if abs_err > max_rb_abs:
                    max_rb_abs = abs_err
                if abs_err > rigid_body_abs_tol:
                    rigid_body_failed = True
                rb_norm = abs_err / max(rigid_body_abs_tol, 1e-12)
                if rb_norm > worst_score and worst_mode is None:
                    worst_score = rb_norm
                    worst_mode = {
                        "subcase_id": sc_id,
                        "mode_no": mode_no,
                        "computed": c_val,
                        "reference": r_val,
                        "abs_err": abs_err,
                        "rel_err": None,
                        "is_rigid_body": True,
                    }
            else:
                rel_err = abs_err / max(abs(r_val), 1e-12)
                if rel_err > max_rel:
                    max_rel = rel_err
                if rel_err > worst_score:
                    worst_score = rel_err
                    worst_mode = {
                        "subcase_id": sc_id,
                        "mode_no": mode_no,
                        "computed": c_val,
                        "reference": r_val,
                        "abs_err": abs_err,
                        "rel_err": rel_err,
                        "is_rigid_body": False,
                    }

    if expected_ref_modes == 0:
        status = GOLDEN_STATUS_NO_EIGEN_IN_REF
        golden_status = "no_eigen_table"
    elif non_finite:
        status = GOLDEN_STATUS_MISMATCH
        golden_status = "non_finite"
        max_rel = float("nan")
    elif matched_modes < expected_ref_modes:
        status = GOLDEN_STATUS_PARTIAL_COVERAGE
        golden_status = "partial_coverage"
    elif rigid_body_failed:
        status = GOLDEN_STATUS_MISMATCH
        golden_status = "rigid_body_mismatch"
    elif max_rel > l3_tol:
        status = GOLDEN_STATUS_MISMATCH
        golden_status = "mismatch"
    elif max_rel > exact_tol:
        status = GOLDEN_STATUS_L3_ENGINEERING
        golden_status = "l3_engineering"
    else:
        status = GOLDEN_STATUS_EXACT
        golden_status = GOLDEN_STATUS_EXACT

    out: dict[str, Any] = {
        "mode": mode,
        "quantity": quantity,
        "ref_kind": ref_kind,
        "ref_path": ref_path,
        "status": status,
        "golden_status": golden_status,
        "requested_subcases": req_scs,
        "matched_subcases": list(req_scs),
        "missing_subcases": [],
        "matched_modes": matched_modes,
        "expected_ref_modes": expected_ref_modes,
        "computed_modes": computed_modes,
        "missing_modes": max(expected_ref_modes - matched_modes, 0),
        "coverage_ratio": (
            matched_modes / expected_ref_modes if expected_ref_modes > 0 else 0.0
        ),
        "rigid_body_modes_checked": rigid_body_modes_checked,
        "max_rigid_body_abs_err": max_rb_abs,
        "max_abs_err": max_abs,
        "max_rel_err": max_rel if math.isfinite(max_rel) else None,
    }
    if matched_via_preload:
        out["matched_via_preload_subcase"] = matched_via_preload
    if worst_mode is not None:
        out["worst_mode"] = worst_mode
    return out


def classify_golden_check(
    golden_check: Mapping[str, Any] | None,
    *,
    golden_abs_tol: float = DEFAULT_GOLDEN_ABS_TOL,
    eigen_l3_tol: float = DEFAULT_EIGEN_L3_TOL,
) -> str:
    """Categorize any `golden_check` dict/None into the canonical golden categories."""
    if not golden_check:
        return GOLDEN_STATUS_NO_REF

    raw_status = golden_check.get("status")
    raw_gstatus = golden_check.get("golden_status")

    if raw_status == GOLDEN_STATUS_NO_REF or raw_gstatus == GOLDEN_STATUS_NO_REF:
        return GOLDEN_STATUS_NO_REF

    if raw_status == GOLDEN_STATUS_NO_DISP_IN_REF or raw_gstatus in (
        "no_disp_table",
        GOLDEN_STATUS_NO_DISP_IN_REF,
    ):
        return GOLDEN_STATUS_NO_DISP_IN_REF

    if raw_status == GOLDEN_STATUS_NO_EIGEN_IN_REF or raw_gstatus in (
        "no_eigen_table",
        "missing_cycles_column",
        "op2_eigen_not_supported",
        GOLDEN_STATUS_NO_EIGEN_IN_REF,
    ):
        return GOLDEN_STATUS_NO_EIGEN_IN_REF

    if raw_gstatus in (
        "missing_subcase",
        "missing_computed_subcase",
        "zero_matched_nodes",
        "no_requested_subcases",
        "check_error",
    ):
        return GOLDEN_STATUS_UNMATCHED

    if raw_status in (
        GOLDEN_STATUS_UNMATCHED,
        "CHECK_ERROR",
        "missing_subcase",
    ):
        return GOLDEN_STATUS_UNMATCHED

    if raw_status == "NO_DISP_TABLE":
        return GOLDEN_STATUS_NO_DISP_IN_REF

    if raw_status == GOLDEN_STATUS_PARTIAL_COVERAGE or raw_gstatus == "partial_coverage":
        return GOLDEN_STATUS_PARTIAL_COVERAGE

    if raw_status == GOLDEN_STATUS_MISMATCH or raw_gstatus in (
        "mismatch",
        "non_finite",
        "rigid_body_mismatch",
    ):
        return GOLDEN_STATUS_MISMATCH

    # Check mode coverage invariants if eigenvalue fields are present
    is_eigen = (
        golden_check.get("mode") == "eigen_mode_by_mode"
        or "expected_ref_modes" in golden_check
    )
    if is_eigen:
        matched_m = golden_check.get("matched_modes")
        expected_m = golden_check.get("expected_ref_modes")
        if matched_m is not None and expected_m is not None and int(expected_m) > 0:
            if int(matched_m) < int(expected_m):
                return GOLDEN_STATUS_PARTIAL_COVERAGE

    # Check node coverage invariants if displacement fields are present
    matched = golden_check.get("matched_nodes")
    expected = golden_check.get("required_nodes")
    if expected is None:
        expected = golden_check.get("expected_ref_nodes")
    if matched is not None and expected is not None and int(expected) > 0:
        if int(matched) == 0:
            return GOLDEN_STATUS_UNMATCHED
        if int(matched) < int(expected):
            return GOLDEN_STATUS_PARTIAL_COVERAGE

    if raw_status == GOLDEN_STATUS_L3_ENGINEERING or raw_gstatus == "l3_engineering":
        return GOLDEN_STATUS_L3_ENGINEERING

    # Check numeric max_rel_err if present
    if "max_rel_err" in golden_check:
        val = golden_check["max_rel_err"]
        if val is None or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            return GOLDEN_STATUS_MISMATCH
        fval = float(val)
        if is_eigen:
            if fval > eigen_l3_tol:
                return GOLDEN_STATUS_MISMATCH
            if fval > golden_abs_tol:
                return GOLDEN_STATUS_L3_ENGINEERING
            return GOLDEN_STATUS_EXACT
        if fval > golden_abs_tol:
            return GOLDEN_STATUS_MISMATCH
        return GOLDEN_STATUS_EXACT

    if raw_status == GOLDEN_STATUS_EXACT:
        return GOLDEN_STATUS_EXACT

    return GOLDEN_STATUS_UNMATCHED


# ---------------------------------------------------------------------------
# Absolute Quality Gate & Baseline Regression Comparison
# ---------------------------------------------------------------------------

def _has_active_golden_check(record: Mapping[str, Any]) -> bool:
    gc = record.get("golden_check")
    if not isinstance(gc, Mapping) or not gc:
        return False
    if gc.get("status") in (
        GOLDEN_STATUS_NO_REF,
        GOLDEN_STATUS_NO_DISP_IN_REF,
        GOLDEN_STATUS_NO_EIGEN_IN_REF,
    ) or gc.get("golden_status") in (
        GOLDEN_STATUS_NO_REF,
        GOLDEN_STATUS_NO_DISP_IN_REF,
        GOLDEN_STATUS_NO_EIGEN_IN_REF,
        "no_disp_table",
        "no_eigen_table",
        "missing_cycles_column",
        "op2_eigen_not_supported",
    ):
        return False
    if "max_rel_err" in gc and gc["max_rel_err"] is not None:
        return True
    if gc.get("status") in (
        GOLDEN_STATUS_EXACT,
        GOLDEN_STATUS_L3_ENGINEERING,
        GOLDEN_STATUS_PARTIAL_COVERAGE,
        GOLDEN_STATUS_MISMATCH,
    ):
        return True
    return False


def _is_non_rigid_mpc_record(record: Mapping[str, Any]) -> bool:
    """Return True if the deck is explicitly flagged as using general non-rigid MPCs."""
    if (
        record.get("non_rigid_mpc")
        or record.get("has_mpc")
        or record.get("has_general_mpc")
    ):
        return True
    meta = record.get("metadata")
    if isinstance(meta, Mapping):
        inv = meta.get("card_inventory")
        if isinstance(inv, Mapping):
            consts = inv.get("constraints")
            if isinstance(consts, Mapping):
                if (consts.get("MPC", 0) or 0) > 0 or (consts.get("MPCADD", 0) or 0) > 0:
                    return True
    return False


def _check_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if not isinstance(val, (int, float)):
        return False
    return math.isfinite(float(val))


# Output names differ across static, modal, frequency and transient analyses.
# Only metrics actually provided by this SOL may be reduced. Never default to zero.
_STATIC = {
    "max_displacement": "max_displacement",
    "max_eq_force_error": "equilibrium_force_error",
    "max_eq_moment_error": "equilibrium_moment_error",
    "max_backward_error": "backward_error",
}
_EIGEN = {k: k for k in ("max_eigen_residual", "max_orthogonality_error")}
_FREQ = {"max_displacement": "peak_displacement_mag", "max_backward_error": "max_backward_error"}
_TRANSIENT = {"max_displacement": "peak_displacement"}
_SOL_METRICS = {
    "SOL 101": _STATIC,
    "SOL 103": _EIGEN,
    "SOL 105": _EIGEN,
    "SOL 106": {"max_displacement": "max_displacement", "max_eq_force_error": "equilibrium_force_error",
                "max_kappa": "max_kappa", "final_load_factor": "final_load_factor"},
    "SOL 108": _FREQ,
    "SOL 109": _TRANSIENT,
    "SOL 111": _FREQ,
    "SOL 112": _TRANSIENT,
}


def summarize_cli_result(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize one CLI result. A missing or nonfinite measurement is an error."""
    sol = payload.get("sol_type")
    if sol not in _SOL_METRICS:
        raise ValueError(f"Unsupported CLI result type {sol!r}")
    cases = payload.get("subcases")
    if sol == "SOL 106" and not cases:
        sc = {key: payload[key] for key in _SOL_METRICS[sol].values() if key in payload}
        if payload.get("executed_steps"):
            sc["subcase_id"] = payload["executed_steps"][-1]
        cases = [sc]
    if not isinstance(cases, list) or not cases or not all(isinstance(sc, Mapping) for sc in cases):
        raise ValueError(f"{sol} requires at least one subcase")
    result = {"sol_type": sol, "subcases": cases}
    for dest, key in _SOL_METRICS[sol].items():
        values = [sc.get(key) for sc in cases]
        if not all(_check_finite_number(v) for v in values):
            raise ValueError(f"{sol} has missing or nonfinite {key}")
        result[dest] = values[-1] if dest == "final_load_factor" else max(abs(v) for v in values)
    return result


def evaluate_pass_solve_quality(
    record: Mapping[str, Any],
    *,
    max_backward_error_tol: float = DEFAULT_MAX_BACKWARD_ERROR_TOL,
    max_eq_force_error_tol: float = DEFAULT_MAX_EQ_FORCE_ERROR_TOL,
    max_eq_moment_error_tol: float = DEFAULT_MAX_EQ_MOMENT_ERROR_TOL,
    golden_abs_tol: float = DEFAULT_GOLDEN_ABS_TOL,
    eigen_l3_tol: float = DEFAULT_EIGEN_L3_TOL,
    allow_non_rigid_mpc_moment: bool = True,
    allow_l3_engineering: bool = True,
) -> list[dict[str, Any]]:
    """Run absolute quality checks on a single `PASS_SOLVE` deck record."""
    failures: list[dict[str, Any]] = []
    did = str(record.get("id", "<unknown>"))

    sol = record.get("sol_type")
    # Historical baseline records without a SOL tag remain comparable.
    if sol is not None:
        if sol not in _SOL_METRICS:
            failures.append({"id": did, "reason": "unknown_sol_type", "sol_type": sol})
        for metric in _SOL_METRICS.get(sol, {}):
            if record.get(metric) is None:
                failures.append({"id": did, "reason": "missing_metric", "metric": metric})
        if "subcases" in record:
            try:
                normalized = summarize_cli_result(record)
                for metric in _SOL_METRICS[sol]:
                    if normalized[metric] != record.get(metric):
                        failures.append({"id": did, "reason": "inconsistent_metric", "metric": metric})
            except ValueError as exc:
                failures.append({"id": did, "reason": "invalid_subcase", "detail": str(exc)})
    for metric, limit in (("max_eigen_residual", 1e-6), ("max_orthogonality_error", 1e-5)):
        value = record.get(metric)
        if _check_finite_number(value) and abs(float(value)) > limit:
            failures.append({"id": did, "reason": "eigen_metric_exceeds_tol",
                             "metric": metric, "value": value, "tolerance": limit})

    # 1. Finite metric checks (top-level and per-subcase)
    for metric in (
        "max_kappa", "final_load_factor",
        "max_displacement",
        "max_backward_error",
        "max_eq_force_error",
        "max_eq_moment_error",
        "max_eigen_residual",
        "max_orthogonality_error",
    ):
        if metric in record and record[metric] is not None:
            if not _check_finite_number(record[metric]):
                failures.append({
                    "id": did,
                    "reason": "non_finite_metric",
                    "metric": metric,
                    "value": record[metric],
                })

    subcases = record.get("subcases")
    if isinstance(subcases, Sequence) and not isinstance(subcases, (str, bytes)):
        for idx, sc in enumerate(subcases):
            if not isinstance(sc, Mapping):
                continue
            sc_id = sc.get("subcase_id", idx + 1)
            for sc_metric in (
                "max_displacement",
                "backward_error",
                "equilibrium_force_error",
                "equilibrium_moment_error",
                "max_eigen_residual",
                "max_orthogonality_error",
            ):
                if sc_metric in sc and sc[sc_metric] is not None:
                    if not _check_finite_number(sc[sc_metric]):
                        failures.append({
                            "id": did,
                            "reason": "non_finite_subcase_metric",
                            "subcase_id": sc_id,
                            "metric": sc_metric,
                            "value": sc[sc_metric],
                        })

    # 2. Backward error threshold
    bw = record.get("max_backward_error")
    if bw is not None and _check_finite_number(bw):
        if abs(float(bw)) > max_backward_error_tol:
            failures.append({
                "id": did,
                "reason": "backward_error_exceeds_tol",
                "metric": "max_backward_error",
                "value": float(bw),
                "tolerance": max_backward_error_tol,
            })

    # 3. Global force equilibrium threshold
    eq_f = record.get("max_eq_force_error")
    non_rigid_mpc = _is_non_rigid_mpc_record(record)
    force_exempt = bool(record.get("non_rigid_mpc_force_exempt")) and non_rigid_mpc
    if eq_f is not None and _check_finite_number(eq_f) and not force_exempt:
        if abs(float(eq_f)) > max_eq_force_error_tol:
            failures.append({
                "id": did,
                "reason": "eq_force_error_exceeds_tol",
                "metric": "max_eq_force_error",
                "value": float(eq_f),
                "tolerance": max_eq_force_error_tol,
            })

    # 4. Global moment equilibrium threshold (general non-rigid MPC may supply external moment)
    eq_m = record.get("max_eq_moment_error")
    moment_exempt = allow_non_rigid_mpc_moment and non_rigid_mpc
    if eq_m is not None and _check_finite_number(eq_m) and not moment_exempt:
        if abs(float(eq_m)) > max_eq_moment_error_tol:
            failures.append({
                "id": did,
                "reason": "eq_moment_error_exceeds_tol",
                "metric": "max_eq_moment_error",
                "value": float(eq_m),
                "tolerance": max_eq_moment_error_tol,
            })

    # 5. Golden reference check: if reference table is present, must pass tolerance
    gc = record.get("golden_check")
    category = classify_golden_check(
        gc,
        golden_abs_tol=golden_abs_tol,
        eigen_l3_tol=eigen_l3_tol,
    )
    allowed_categories = {
        GOLDEN_STATUS_NO_REF,
        GOLDEN_STATUS_NO_DISP_IN_REF,
        GOLDEN_STATUS_NO_EIGEN_IN_REF,
        GOLDEN_STATUS_EXACT,
    }
    if allow_l3_engineering:
        allowed_categories.add(GOLDEN_STATUS_L3_ENGINEERING)
    if category not in allowed_categories:
        detail: dict[str, Any] = {
            "id": did,
            "reason": f"golden_{category.lower()}",
            "golden_category": category,
            "golden_status": (
                gc.get("golden_status", gc.get("status"))
                if isinstance(gc, Mapping)
                else None
            ),
        }
        if isinstance(gc, Mapping):
            if "max_rel_err" in gc:
                detail["max_rel_err"] = gc["max_rel_err"]
            if "matched_nodes" in gc:
                detail["matched_nodes"] = gc["matched_nodes"]
            if "expected_ref_nodes" in gc:
                detail["expected_ref_nodes"] = gc["expected_ref_nodes"]
            if "matched_modes" in gc:
                detail["matched_modes"] = gc["matched_modes"]
            if "expected_ref_modes" in gc:
                detail["expected_ref_modes"] = gc["expected_ref_modes"]
            if "missing_subcases" in gc and gc["missing_subcases"]:
                detail["missing_subcases"] = gc["missing_subcases"]
            if "ref_path" in gc:
                detail["ref_path"] = gc["ref_path"]
        failures.append(detail)

    return failures


def compare_against_baseline(
    current_records: Sequence[Mapping[str, Any]],
    baseline_data: Mapping[str, Any],
    *,
    mode: str = "full",
    expected_ids: Collection[str] | None = None,
    eq_abs_tol: float = DEFAULT_EQ_ABS_TOL,
    eq_rel_factor: float = DEFAULT_EQ_REL_FACTOR,
    golden_abs_tol: float = DEFAULT_GOLDEN_ABS_TOL,
    golden_rel_factor: float = DEFAULT_GOLDEN_REL_FACTOR,
    max_backward_error_tol: float = DEFAULT_MAX_BACKWARD_ERROR_TOL,
    max_eq_force_error_tol: float = DEFAULT_MAX_EQ_FORCE_ERROR_TOL,
    max_eq_moment_error_tol: float = DEFAULT_MAX_EQ_MOMENT_ERROR_TOL,
    allow_non_rigid_mpc_moment: bool = True,
) -> dict[str, Any]:
    """Compare current run against baseline with strict absolute + relative gates.

    Modes:
    - `mode="full"` (default): every deck ID in `baseline_data["results"]` (or
      `expected_ids` if explicitly supplied) must be present in `current_records`.
    - `mode="subset"`: requires explicit `expected_ids`; every ID in
      `expected_ids` must be present in `current_records`.
    """
    if mode not in ("full", "subset"):
        raise ValueError(f"Unsupported compare mode {mode!r}; expected 'full' or 'subset'")
    if mode == "subset" and expected_ids is None:
        raise ValueError("mode='subset' requires explicit expected_ids")

    base_results = baseline_data.get("results", [])
    base_by_id: dict[str, Mapping[str, Any]] = {r["id"]: r for r in base_results}
    cur_by_id: dict[str, Mapping[str, Any]] = {r["id"]: r for r in current_records}

    # 1. Expected ID-set completeness check (no silent drops)
    if mode == "full":
        required_ids = set(expected_ids) if expected_ids is not None else set(base_by_id.keys())
    else:
        required_ids = set(expected_ids or ())

    missing_cases: list[dict[str, Any]] = []
    for did in sorted(required_ids):
        if did not in cur_by_id:
            b = base_by_id.get(did)
            missing_cases.append({
                "id": did,
                "baseline_status": b.get("status") if b else None,
            })

    newly_unlocked: list[dict[str, Any]] = []
    status_regressions: list[dict[str, Any]] = []
    solve_failures: list[dict[str, Any]] = []
    eq_regressions: list[dict[str, Any]] = []
    golden_regressions: list[dict[str, Any]] = []
    golden_improvements: list[dict[str, Any]] = []
    absolute_quality_failures: list[dict[str, Any]] = []
    lost_references: list[dict[str, Any]] = []

    golden_summary: dict[str, int] = {cat: 0 for cat in GOLDEN_CATEGORIES}

    for did, cur in sorted(cur_by_id.items()):
        cur_status = cur.get("status")

        if cur_status in ("INSPECT_OK_SOLVE_FAIL", "TIMEOUT"):
            solve_failures.append({
                "id": did,
                "status": cur_status,
                "stage": cur.get("solve_stage") or cur.get("timeout_stage"),
                "stderr": (cur.get("solve_stderr") or cur.get("error_message") or "")[:200],
            })

        # Absolute quality gate applies to EVERY PASS_SOLVE deck (existing & newly unlocked!)
        if cur_status == "PASS_SOLVE":
            cat = classify_golden_check(
                cur.get("golden_check"),
                golden_abs_tol=golden_abs_tol,
            )
            golden_summary[cat] = golden_summary.get(cat, 0) + 1
            absolute_quality_failures.extend(
                evaluate_pass_solve_quality(
                    cur,
                    max_backward_error_tol=max_backward_error_tol,
                    max_eq_force_error_tol=max_eq_force_error_tol,
                    max_eq_moment_error_tol=max_eq_moment_error_tol,
                    golden_abs_tol=golden_abs_tol,
                    allow_non_rigid_mpc_moment=allow_non_rigid_mpc_moment,
                )
            )

        base = base_by_id.get(did)
        if not base:
            if cur_status == "PASS_SOLVE":
                newly_unlocked.append({"id": did, "prev_status": "NEW_DECK"})
            continue

        base_status = base.get("status")
        if base_status == "PASS_SOLVE" and cur_status != "PASS_SOLVE":
            status_regressions.append({
                "id": did,
                "prev_status": base_status,
                "new_status": cur_status,
                "detail": cur.get("error_message") or cur.get("solve_stderr") or "",
            })
        elif base_status == "EXPECTED_SINGULAR_FAIL" and cur_status != "EXPECTED_SINGULAR_FAIL":
            status_regressions.append({
                "id": did,
                "prev_status": base_status,
                "new_status": cur_status,
                "detail": cur.get("error_message") or cur.get("solve_stderr") or "",
            })
        elif (
            base_status in ("FAIL_CLOSED_UNSUPPORTED_PHYSICS", "FAIL_CLOSED_ALTER")
            and cur_status == "PARSE_ERROR"
        ):
            status_regressions.append({
                "id": did,
                "prev_status": base_status,
                "new_status": cur_status,
                "detail": cur.get("error_message") or "",
            })
        elif base_status != "PASS_SOLVE" and cur_status == "PASS_SOLVE":
            newly_unlocked.append({"id": did, "prev_status": base_status})

        if base_status == "PASS_SOLVE" and cur_status == "PASS_SOLVE":
            # Relative equilibrium / backward error regression check
            for metric in ("max_eq_force_error", "max_eq_moment_error", "max_backward_error"):
                raw_b = base.get(metric)
                raw_c = cur.get(metric)
                if raw_b is None or raw_c is None:
                    continue
                if not (_check_finite_number(raw_b) and _check_finite_number(raw_c)):
                    continue
                bval = float(raw_b)
                cval = float(raw_c)
                thresh = max(bval * eq_rel_factor, bval + eq_abs_tol)
                if cval > eq_abs_tol and cval > thresh:
                    eq_regressions.append({
                        "id": did,
                        "metric": metric,
                        "baseline": bval,
                        "current": cval,
                        "threshold": thresh,
                    })

            # Lost-reference & lost-coverage check
            base_had_ref = _has_active_golden_check(base)
            cur_has_ref = _has_active_golden_check(cur)
            bg = base.get("golden_check") or {}
            cg = cur.get("golden_check") or {}
            if base_had_ref and not cur_has_ref:
                lost_references.append({
                    "id": did,
                    "reason": "golden_reference_lost",
                    "baseline_ref_path": bg.get("ref_path") if isinstance(bg, Mapping) else None,
                    "baseline_max_rel_err": bg.get("max_rel_err") if isinstance(bg, Mapping) else None,
                    "current_status": (
                        cg.get("status") if isinstance(cg, Mapping) and cg else None
                    ),
                })
            elif base_had_ref and cur_has_ref:
                base_matched = bg.get("matched_nodes")
                cur_matched = cg.get("matched_nodes")
                if (
                    base_matched is not None
                    and cur_matched is not None
                    and int(cur_matched) < int(base_matched)
                ):
                    lost_references.append({
                        "id": did,
                        "reason": "golden_node_coverage_dropped",
                        "baseline_matched_nodes": int(base_matched),
                        "current_matched_nodes": int(cur_matched),
                    })
                base_matched_modes = bg.get("matched_modes")
                cur_matched_modes = cg.get("matched_modes")
                if (
                    base_matched_modes is not None
                    and cur_matched_modes is not None
                    and int(cur_matched_modes) < int(base_matched_modes)
                ):
                    lost_references.append({
                        "id": did,
                        "reason": "golden_mode_coverage_dropped",
                        "baseline_matched_modes": int(base_matched_modes),
                        "current_matched_modes": int(cur_matched_modes),
                    })

                # Relative golden displacement error regression check
                if (
                    "max_rel_err" in bg
                    and "max_rel_err" in cg
                    and _check_finite_number(bg["max_rel_err"])
                    and _check_finite_number(cg["max_rel_err"])
                ):
                    bval = float(bg["max_rel_err"])
                    cval = float(cg["max_rel_err"])
                    thresh = max(bval * golden_rel_factor, bval + golden_abs_tol)
                    if cval > golden_abs_tol and cval > thresh:
                        golden_regressions.append({
                            "id": did,
                            "ref_path": cg.get("ref_path"),
                            "baseline_rel_err": bval,
                            "current_rel_err": cval,
                            "threshold": thresh,
                        })
                    elif bval > 1e-3 and cval <= golden_abs_tol:
                        golden_improvements.append({
                            "id": did,
                            "baseline_rel_err": bval,
                            "current_rel_err": cval,
                        })

    negative_tests = {
        "baseline_expected_singular_fail": sum(
            1 for r in base_results if r.get("status") == "EXPECTED_SINGULAR_FAIL"
        ),
        "current_expected_singular_fail": sum(
            1 for r in current_records if r.get("status") == "EXPECTED_SINGULAR_FAIL"
        ),
        "baseline_parse_error": sum(
            1 for r in base_results if r.get("status") == "PARSE_ERROR"
        ),
        "current_parse_error": sum(
            1 for r in current_records if r.get("status") == "PARSE_ERROR"
        ),
    }

    gate_passed = (
        len(status_regressions) == 0
        and len(solve_failures) == 0
        and len(eq_regressions) == 0
        and len(golden_regressions) == 0
        and len(absolute_quality_failures) == 0
        and len(lost_references) == 0
        and len(missing_cases) == 0
    )

    return {
        "gate_passed": gate_passed,
        "mode": mode,
        "compared_decks": len(cur_by_id),
        "expected_decks": len(required_ids),
        "missing_cases": missing_cases,
        "newly_unlocked": newly_unlocked,
        "status_regressions": status_regressions,
        "inspect_ok_solve_fail": solve_failures,
        "equilibrium_regressions": eq_regressions,
        "golden_regressions": golden_regressions,
        "golden_improvements": golden_improvements,
        "absolute_quality_failures": absolute_quality_failures,
        "lost_references": lost_references,
        "golden_summary": golden_summary,
        "negative_tests": negative_tests,
    }
