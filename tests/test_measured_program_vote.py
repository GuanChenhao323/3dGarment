import math

import numpy as np
from score_rule_recovery import agreement

from experiments.structure import measured_program_vote as measured
from experiments.structure import program_availability as audit


def test_measured_bank_discards_labels():
    x = [[200, 200.5], [110, 100], [100, 111], [100, 101.5], [103, 100]]
    y = measured.measure({"a": [(2, x, None)]})
    assert y == measured.measure({"a": [(2, x, ["wrong"])]})
    assert y["a"][0][:2] == (2, x)
    a = y["a"][0][2]
    assert [t for t, z in a] == [0, 3, 4, 2, 1]
    assert math.isclose(a[1][1], 1.1) and math.isclose(a[3][1], 0.015)


def test_side_value_and_role_failures():
    target = np.array([[0, 0, 0], [1, 0.1, 100], [4, 1.5, 200]])
    x = np.array([[[0, 0], [2, 0.1], [4, 1.6]], [[3, 1.5], [1, 0.1], [3, 1.5]]])
    u = audit.limits(x, target)
    assert u == {
        "whole": 0,
        "combine": 0,
        "wrong_kind": 0,
        "wrong_side": 0,
        "wrong_amount": 1,
        "closest": 2,
    }
    x[0, 2, 1] = 1.5
    assert (
        audit.limits(x, target)["combine"] == 1
        and audit.limits(x, target)["whole"] == 0
    )


def test_training_support_matches_reference_convention():
    rng = np.random.default_rng(23)
    n, d = 24, 18
    y = np.stack(
        (rng.integers(0, 5, size=(n, d)), rng.uniform(0.01, 0.3, size=(n, d))), axis=-1
    )
    y[:, :, 1] += np.where(y[:, :, 0] >= 3, 1.1, 0)
    y[:, :, 1][y[:, :, 0] == 0] = 0
    x = rng.uniform(1, 700, size=(n, d, 2))
    hit = measured.pred.agreement(y, x)

    def decode(role):
        return (
            "seam_equal" if not role else "ease" if role < 3 else "gather",
            int(role in (2, 4)),
        )

    for i, j, k in np.ndindex(hit.shape):
        tag, u = y[i, k]
        kind, a = decode(tag)
        tag, v = y[j, k]
        target, b = decode(tag)
        match = agreement(target, v, x[j, k, 1 - b], [kind, [a], [1 - a], u], (b,))
        assert bool(hit[i, j, k]) == bool(match.get("three"))
