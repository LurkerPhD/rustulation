"""Complex nodal translations from pyNastran and the Rustulation SDK, in GRID CD.

Optional corpus dependencies: NumPy and pyNastran. Keep failures distinct from
verified absence of a displacement table. No fallback to static loads or modes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from bdf_gate import (
    GOLDEN_STATUS_NO_DISP_IN_REF,
    GOLDEN_STATUS_UNMATCHED,
    compare_displacement_tables,
)


def compare_frequency_tables(computed, reference, *, model_nodes, ref_path):
    """Compare each (subcase, Hz) independently, including phase and node IDs."""
    info = {
        "mode": "complex_translation_by_frequency",
        "ref_kind": "op2",
        "ref_path": ref_path,
    }
    if not reference or set(computed) != set(reference):
        return {
            **info,
            "status": GOLDEN_STATUS_UNMATCHED,
            "golden_status": "frequency_case_set",
        }
    checks = []
    for sc in sorted(reference):
        rows = computed[sc]
        frequencies = sorted(reference[sc])
        if not frequencies or len(rows) != len(frequencies):
            return {
                **info,
                "status": GOLDEN_STATUS_UNMATCHED,
                "golden_status": "frequency_count",
            }
        for actual, expected in zip(sorted(rows), frequencies):
            # OP2 stores the frequency coordinate as float32. Require a unique
            # association and never interpolate displacement or phase.
            candidates = [
                f for f in frequencies if math.isclose(actual, f, rel_tol=2**-23)
            ]
            if candidates != [expected] or not math.isfinite(expected) or expected < 0:
                return {
                    **info,
                    "status": GOLDEN_STATUS_UNMATCHED,
                    "golden_status": "frequency_grid",
                }
            if set(rows[actual]) != set(reference[sc][expected]):
                return {
                    **info,
                    "status": GOLDEN_STATUS_UNMATCHED,
                    "golden_status": "frequency_nodes",
                }
            result = compare_displacement_tables(
                {sc: rows[actual]},
                {sc: reference[sc][expected]},
                components=6,
                model_nodes=model_nodes,
                **info,
            )
            checks.append({"subcase_id": sc, "frequency_hz": actual, **result})
    failed = [c for c in checks if c["status"] != "EXACT"]
    worst = max(
        failed or checks,
        key=lambda c: (
            c.get("max_rel_err") if c.get("max_rel_err") is not None else math.inf
        ),
    )
    return {
        **worst,
        "points": checks,
        **{
            key: sum(c.get(key, 0) for c in checks)
            for key in (
                "matched_nodes",
                "required_nodes",
                "expected_ref_nodes",
                "missing_nodes",
            )
        },
    }


def check_frequency_op2(record, ref, sdk, rotation):
    import numpy as np
    from pyNastran.op2.op2 import OP2

    reader = OP2(debug=None)
    reader.set_results(["displacements"])
    reader.read_op2(Path(ref["path"]), build_dataframe=False)
    if not reader.displacements:
        if not reader.table_names or any(b"OUG" in name for name in reader.table_names):
            raise ValueError(
                "No readable displacement data despite missing inventory or OUG table"
            )
        return {
            "status": GOLDEN_STATUS_NO_DISP_IN_REF,
            "golden_status": "no_disp_table",
            "ref_kind": "op2",
            "ref_path": ref["rel_path"],
            "tables": [name.decode("ascii") for name in reader.table_names],
        }
    reference = {}
    for sc, table in reader.displacements.items():
        if (
            table.analysis_code != 5
            or not np.iscomplexobj(table.data)
            or not table.is_sort1
        ):
            raise ValueError("Expected SORT1 complex frequency displacements")
        ids = table.node_gridtype[:, 0]
        if len(set(ids)) != len(ids) or not np.all(table.node_gridtype[:, 1] == 1):
            raise ValueError("Expected unique GRID rows")
        points = {}
        for hz, values in zip(table.freqs, table.data, strict=True):
            if hz in points:
                raise ValueError("Duplicate reference frequency")
            points[float(hz)] = {
                int(gid): [*u.real[:3], *u.imag[:3]]
                for gid, u in zip(ids, values, strict=True)
            }
        reference[int(sc)] = points

    case, _ = sdk.import_bdf(record["abs_path"])
    mesh = json.loads(case.to_json())["mesh"]
    ext = mesh["external_ids"]["node_int_to_ext"]
    nodes = (
        list(enumerate(ext))
        if isinstance(ext, list)
        else [(int(i), g) for i, g in ext.items()]
    )
    frames = mesh.get("frames", {})
    node_frames = mesh.get("node_frames", {})
    session = sdk.Session.from_case(case, max_threads=2)
    result = {"SOL 108": session.solve_sol108, "SOL 111": session.solve_sol111}[
        record["sol_type"]
    ]()
    computed = {}
    for sc in result.subcase_ids:
        points = {}
        for point in result.subcase(sc).responses():
            if point.frequency_hz in points:
                raise ValueError("Duplicate computed frequency")
            re = point.displacement_re().as_numpy()
            im = point.displacement_im().as_numpy()
            values = {}
            for i, gid in nodes:
                u = re[i] + 1j * im[i]
                frame = node_frames.get(str(i), 0)
                if frame:
                    u = (
                        rotation(
                            frames[str(frame)], np.asarray(mesh["coords"][i]), np
                        ).T
                        @ u
                    )
                values[int(gid)] = [*u.real, *u.imag]
            points[point.frequency_hz] = values
        computed[sc] = points
    return compare_frequency_tables(
        computed, reference, model_nodes=record["num_nodes"], ref_path=ref["rel_path"]
    )
