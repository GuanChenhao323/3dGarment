import itertools

import pytest
from audit_instruction_conflicts import (
    aligned,
    geometry,
    jointly_possible,
    policies,
    summary,
)
from scipy.optimize import linprog

A = ["a", 0]
B = ["b", 1]
C = ["c", 2]
D = ["d", 3]
E = ["e", 0]
F = ["f", 1]


def test_factor_masks_match_by_identity():
    truth = [["gather", A, B, 1.3], ["gather", C, D, 1.25], ["ease", E, F, 0.1]]
    pred = [["gather", A, B, 1.6], ["gather", D, C, 1.1], ["seam_equal", F, E]]
    out = policies(truth, pred[::-1])
    assert out["predicted"] == pred
    assert out["amount"] == [truth[0], *pred[1:]]
    assert out["role_ease"] == [pred[0], *truth[1:]]
    assert out["declared"] == truth
    assert out["modal"] == [["gather", A, B, 1.1], *pred[1:]]
    with pytest.raises(ValueError):
        aligned(truth, [pred[0]] * 3)


def test_false_positive_and_missing_gathers_are_role_errors():
    truth = [["seam_equal", A, B], ["gather", C, D, 1.25]]
    pred = [["gather", A, B, 1.1], ["ease", D, C, 0.1]]
    p = policies(truth, pred)
    assert p["role"] == truth
    assert p["amount_ease"] == pred


def test_intersection_distinguishes_two_individual_passes():
    ops = [["gather", A, B, 1.2], ["gather", A, B, 1.4]]
    box = ((110, 160), (90, 110))
    assert all(jointly_possible(*box, [t]) for t in ops)
    assert not jointly_possible(*box, ops)


def test_elimination_agrees_with_independent_lp():
    choices = [
        ["seam_equal", A, B],
        ["gather", A, B, 1.3],
        ["gather", B, A, 1.2],
        ["ease", A, B, 0.08],
        ["ease", B, A, 0.15],
    ]
    for ops in itertools.product(choices, repeat=2):
        mat = []
        for op in ops:
            d = (
                1
                if op[0] == "seam_equal"
                else op[3]
                if op[0] == "gather"
                else 1 + op[3]
            )
            for row in ([1 / d, -1], [-1 / d if op[0] == "gather" else -1, 1]):
                mat.append(row if op[1] == A else row[::-1])
        for box in [
            ((30, 60), (36, 60)),
            ((121, 128), (81, 96)),
            ((102, 103), (111, 120)),
            ((10, 10), (10, 10)),
        ]:
            lp = linprog([0, 0], A_ub=mat, b_ub=[3.00001] * 4, bounds=box)
            assert jointly_possible(*box, ops) == lp.success


def test_failed_reference_excluded_from_necessary_count():
    d = geometry(None, [], policies([], []), 0, 0)
    tables = summary([{"population": "other", "tags": [], "source": d, "drawn": d}])
    assert all(r["eligible"] == r["necessary"] == 0 for r in tables["conflicts.csv"])
