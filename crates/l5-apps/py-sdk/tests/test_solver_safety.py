"""Solver acceptance, physical coordinates, load history and field identity."""

import json

import numpy as np
import pytest

import rustulation as rs
from rustulation import _native


@pytest.mark.parametrize("solver", ["pcg", "gmres", "minres"])
def test_balanced_loads_do_not_disguise_iteration_exhaustion(solver):
    nx = 8
    nodes = [f"{1 + i + 9 * j},{i},{j}" for j in range(3) for i in range(9)]
    elems = [
        f"{1 + i + 8 * j},{n},{n + 1},{n + 10},{n + 9}"
        for j in range(2)
        for i in range(nx)
        for n in [1 + i + 9 * j]
    ]
    inp = (
        "*HEADING\nstrip\n*NODE\n"
        + "\n".join(nodes)
        + "\n*ELEMENT,TYPE=CPS4,ELSET=E\n"
        + "\n".join(elems)
        + """
    *MATERIAL,NAME=M
    *ELASTIC
    1000.,0.3
    *SOLID SECTION,ELSET=E,MATERIAL=M
    1.
    *BOUNDARY
    1,1,2
    19,1,1
    *STEP
    *STATIC
    *CLOAD
    13,1,-10.
    15,1,10.
    *END STEP
    """
    )
    case, _ = _native.import_inp_str(inp, units_tag="SI")

    session = rs.Session.from_case(case, max_threads=1)
    accepted = session.solve_sol101(solver="faer_llt")
    with pytest.raises(rs.NumericalFailureError, match="did not converge"):
        session.solve_sol101(solver=solver, tol=1e-10, max_iters=1)
    assert session.snapshot_list()[0]["last_attempt_id"] == accepted.attempt_id
    solved = session.solve_sol101(solver=solver, tol=1e-10, max_iters=1000)
    np.testing.assert_allclose(
        solved.first_subcase().displacement().as_numpy(),
        accepted.first_subcase().displacement().as_numpy(),
        atol=1e-9,
    )


def test_weak_penalty_rejected_before_publication():
    s = rs.Session.from_builtin_uniaxial(
        nx=2,
        ny=2,
        length=1.0,
        thickness=1.0,
        e=1000.0,
        nu=0.3,
        traction=10.0,
        max_threads=1,
    )
    with pytest.raises(rs.NumericalFailureError, match="Penalty constraint"):
        s.solve_sol101(constraint="penalty", penalty_alpha=1.0)
    assert not s.snapshot_list()[0]["has_result"]
    assert (
        s.solve_sol101(constraint="penalty", penalty_alpha=1e8)
        .first_subcase()
        .max_constraint_residual
        < 1e-6
    )


MIXED = """*HEADING
mixed
*NODE
1,0,0
2,1,0
3,0,1
4,2,0
5,3,0
6,3,1
7,2,1
*ELEMENT,TYPE=CPS3,ELSET=TRI
1,1,2,3
*ELEMENT,TYPE=CPS4,ELSET=QUAD
2,4,5,6,7
*MATERIAL,NAME=E
*ELASTIC
1000.,0.
*SOLID SECTION,ELSET=TRI,MATERIAL=E
1.
*SOLID SECTION,ELSET=QUAD,MATERIAL=E
1.
*BOUNDARY
1,1,2
3,1,1
4,1,2
7,1,1
*STEP
*STATIC
*CLOAD
2,1,5.
5,1,10.
6,1,10.
*END STEP
"""


def test_mixed_gauss_offsets():
    case, _ = _native.import_inp_str(MIXED, units_tag="SI")
    session = rs.Session.from_case(case)
    session.solve_sol101()

    def check(elem, gp, stress):
        target = dict(
            name="test",
            quantities=[
                dict(
                    quantity_name="stress_gp",
                    context=dict(
                        units_tag="SI",
                        coord_frame="Global",
                        subcase_id=1,
                        step_id=0,
                        location="GaussPoint",
                        component_order=["xx", "yy", "zz", "xy", "yz", "zx"],
                        smoothing_mode="raw",
                        property_group=None,
                    ),
                    tolerance=dict(
                        abs_tol=1e-7, rel_tol=1e-7, ref_floor=1e-8, tier="L1"
                    ),
                    samples=[
                        dict(
                            external_id=elem,
                            gp_index=gp,
                            values=[stress, 0, 0, 0, 0, 0],
                        )
                    ],
                    top_k=1,
                )
            ],
        )
        return session.evaluate_target(target, subcase_id=1)["passed"]

    assert check(1, 0, 10)
    with pytest.raises(rs.RustulationError, match="gp_index"):
        check(1, 1, 20)
    for i in range(4):
        assert check(2, i, 20)


PLASTIC = """SOL 106
CEND
SPC = 1
NLPARM = 10
SUBCASE 1
 LOAD = 1
SUBCASE 2
 LOAD = 2
BEGIN BULK
GRID, 1, , 0.0, 0.0, 0.0
GRID, 2, , 1.0, 0.0, 0.0
GRID, 3, , 1.0, 1.0, 0.0
GRID, 4, , 0.0, 1.0, 0.0
GRID, 5, , 0.0, 0.0, 1.0
GRID, 6, , 1.0, 0.0, 1.0
GRID, 7, , 1.0, 1.0, 1.0
GRID, 8, , 0.0, 1.0, 1.0
CHEXA, 1, 1, 1, 2, 3, 4, 5, 6,
, 7, 8
PSOLID, 1, 1
MAT1, 1, 200000.0, , 0.3
MATS1, 1, , PLASTIC, 10000.0, 1, 1, 200.0
NLPARM, 10, 5, , AUTO, , 25
, 1.0E-4, 1.0E-4, 1.0E-7
SPC1, 1, 1, 1, 4, 5, 8
SPC1, 1, 2, 1, 2, 5, 6
SPC1, 1, 3, 1, 2, 3, 4
FORCE, 1, 2, 0, 75.0, 1.0, 0.0, 0.0
FORCE, 1, 3, 0, 75.0, 1.0, 0.0, 0.0
FORCE, 1, 6, 0, 75.0, 1.0, 0.0, 0.0
FORCE, 1, 7, 0, 75.0, 1.0, 0.0, 0.0
FORCE, 2, 2, 0, 25.0, 1.0, 0.0, 0.0
FORCE, 2, 3, 0, 25.0, 1.0, 0.0, 0.0
FORCE, 2, 6, 0, 25.0, 1.0, 0.0, 0.0
FORCE, 2, 7, 0, 25.0, 1.0, 0.0, 0.0
ENDDATA
"""

TENSION = """*NODE
1, 0.0, 0.0, 0.0
2, 1.0, 0.0, 0.0
3, 1.0, 1.0, 0.0
4, 0.0, 1.0, 0.0
5, 0.0, 0.0, 1.0
6, 1.0, 0.0, 1.0
7, 1.0, 1.0, 1.0
8, 0.0, 1.0, 1.0
*ELEMENT, TYPE=C3D8, ELSET=EALL
1, 1, 2, 3, 4, 5, 6, 7, 8
*MATERIAL, NAME=STEEL
*ELASTIC
200000.0, 0.3
*PLASTIC
200.0, 0.0
300.0, 0.01
*SOLID SECTION, ELSET=EALL, MATERIAL=STEEL
*BOUNDARY
1, 1, 3
4, 1, 1
5, 1, 1
8, 1, 1
2, 2, 3
3, 3, 3
6, 2, 2
*STEP
*STATIC
*CLOAD
2, 1, 75.0
3, 1, 75.0
6, 1, 75.0
7, 1, 75.0
*END STEP
"""


def test_j2_round_trip_and_independent_anchor_identity():
    original, _ = _native.import_bdf_str(PLASTIC)
    session = rs.Session.from_case(original)
    first = session.create_sol106_stepper(subcase_id=1)
    assert first.step_increment(1.0)["converged"]
    anchor = first.capture_anchor()
    for case_id, bbar in [(2, False), (1, True)]:
        other = session.create_sol106_stepper(subcase_id=case_id, use_bbar=bbar)
        assert not other.is_anchor_compatible(anchor, expected_path_prefix=[1.0])
        with pytest.raises(rs.VersionMismatchError):
            other.restore_anchor(anchor, expected_path_prefix=[1.0])
        assert other.current_load_factor == 0
    compatible = session.create_sol106_stepper(subcase_id=1, solver="faer_llt")
    compatible.restore_anchor(anchor, expected_path_prefix=[1.0])
    assert compatible.max_kappa == pytest.approx(0.01)

    out, report = _native.export_bdf(original)
    assert report.is_lossless and "MATS1" in out and "NLPARM" in out
    copied, _ = _native.import_bdf_str(out)
    assert (
        json.loads(copied.to_json())["nlparms"]
        == json.loads(original.to_json())["nlparms"]
    )
    for case in [original, copied]:
        s = rs.Session.from_case(case)
        recipes = s.preflight()["compatible_recipes"]
        recipe_ids = {r["recipe_id"] for r in recipes}
        assert "elimination__faer_llt__autospc_off" in recipe_ids
        assert "elimination__faer_lu__autospc_off" in recipe_ids
        assert all(r["constraint_method"]["method"] == "elimination" for r in recipes)
        r = s.solve_sol106([1.0], subcase_id=1)
        assert r.max_kappa == pytest.approx(0.01)
        assert r.max_displacement == pytest.approx(first.max_displacement)
        assert len(r.increments()) == 5
        assert s.snapshot_list()[0]["result_slot"] == "sol106.result"
        assert s.solve_sol106([1.0], subcase_id=2).max_kappa == 0


def test_cd_rotation_preserves_global_displacement_and_reaction():
    base = (
        "\n".join(
            x
            for x in PLASTIC.splitlines()
            if not x.startswith(("MATS1", "NLPARM", ", 1.0E-4"))
        )
        + "\n"
    )
    rotated = base.replace(
        "GRID, 8, , 0.0, 1.0, 1.0",
        "CORD2R,10,,0.,0.,0.,0.,0.,1.\n,0.,1.,0.\nGRID, 8, , 0.0, 1.0, 1.0, 10",
    )
    rotated = rotated.replace(
        "SPC1, 1, 1, 1, 4, 5, 8", "SPC1, 1, 1, 1, 4, 5\nSPC1, 1, 2, 8"
    )

    def solve(deck):
        case, _ = _native.import_bdf_str(deck)
        return rs.Session.from_case(case).solve_sol106([1.0], subcase_id=1)

    a, b = solve(base), solve(rotated)
    np.testing.assert_allclose(
        a.displacement().as_numpy(), b.displacement().as_numpy(), atol=1e-12
    )
    np.testing.assert_allclose(
        a.reaction().as_numpy(), b.reaction().as_numpy(), atol=1e-10
    )


def test_sequential_unloading_preserves_history():
    model = TENSION + TENSION[TENSION.index("*STEP") :].replace("75.0", "25.0").replace(
        "*CLOAD", "*CLOAD, OP=NEW"
    )
    case, _ = _native.import_inp_str(model, units_tag="SI")
    session = rs.Session.from_case(case)
    control = session.create_sol106_stepper(subcase_id=1)
    for factor in [1.0, 1.0 / 3]:
        assert control.step_increment(factor)["converged"]
    for selected in [None, 2]:
        result = session.solve_sol106([1.0], subcase_id=selected)
        assert result.max_kappa == pytest.approx(0.01)
        assert result.max_displacement == pytest.approx(control.max_displacement)
    with pytest.raises(rs.RustulationError, match="parent"):
        session.create_sol106_stepper(subcase_id=2)


def test_failed_increment_recovery_obeys_retention_and_preserves_accepted_result():
    case, _ = _native.import_inp_str(TENSION, units_tag="SI")
    session = rs.Session.from_case(case)
    session.solve_sol106([1.0], solver="solver.faer_lu")
    accepted = session.snapshot_list()[0]["last_attempt_id"]
    for count in [2, 0]:
        with pytest.raises(rs.NumericalFailureError, match="max_iters"):
            session.solve_sol106(
                [0.25, 1.0],
                max_iters=1,
                max_cutbacks=0,
                initial_step_size=0.25,
                max_anchors=count,
            )
        assert session.last_failed_attempt["attempt_id"] > accepted
        assert session.snapshot_list()[0]["last_attempt_id"] == accepted
        anchor = session.last_sol106_recovery_anchor
        if count:
            assert anchor.load_factor == pytest.approx(0.5)
        else:
            assert anchor is None
