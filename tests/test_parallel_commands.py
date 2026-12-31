"""The two drafts may disagree on order, edge inventory or orientation."""

import json

import pytest

from experiments.structure import parallel_commands as p

A = ["a", 0]
B = ["b", 1]
E = ["seam_equal", A, B]
D = ["gather", B, A, 1.4]


def draft(reverse=False, flip=1, n=3):
    s = [B, A, flip] if reverse else [A, B, flip]
    return json.dumps(
        {
            "panels": [
                {"name": "a", "edges": [0] * n},
                {"name": "b", "edges": [0] * 4},
            ],
            "stitches": [s],
        }
    )


def test_directed_transport():
    base = p.indexed(draft(), [E])
    for reverse in (True, False):
        assert p.transplant(base, p.indexed(draft(reverse), [D])) == ([D], 1)
        assert p.transplant(
            base, p.indexed(draft(reverse), [["seam_equal", B, A]])
        ) == ([E], 0)
    for other in (draft(flip=0), draft(n=4)):
        assert p.transplant(base, p.indexed(other, [D])) == ([E], 0)
    assert p.transplant(base, {}) == ([E], 0)


def test_same_addresses_different_values():
    base = p.indexed(draft(), [D])
    for cmd in (["gather", A, B, 1.4], ["gather", B, A, 1.3], ["ease", B, A, 0.1], E):
        assert p.transplant(base, p.indexed(draft(True), [cmd])) == ([cmd], 1)
    with pytest.raises(ValueError):
        p.indexed(draft(), [E, D])
    with pytest.raises(ValueError):
        p.transplant(base, {next(iter(base)): ["ease", A, ["c", 1], 0.1]})


def test_invalid_donor_does_not_filter_or_change_recipient():
    x = {"invalid": "rejected"}
    y = {"variants": {"procedure": {"owner": "equal"}, "equal": {"operations": [E]}}}
    assert p.project({}, {"geometry": x, "program": y}) is None
    r = p.project({"geometry": draft()}, {"geometry": y, "program": x})
    assert (r["valid"], r["overlap"], r["count"]) == (0, 0, 1)
    assert all(
        v == {"changed": 0, "solution": {"reuse": "original"}}
        for v in r["arms"].values()
    )
