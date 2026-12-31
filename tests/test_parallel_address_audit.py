"""Separate serialized order, generated numbering and references."""

from experiments.structure import parallel_address_audit as a
from tests.test_parallel_commands import A, B, D, draft


def test_same_side_after_reordered_serialization():
    x = ["u", 4]
    y = ["v", 1]

    def edges(text, pair):
        trace = [{"stitch": 0, "source": "gt_match", "gt": pair}]
        return next(iter(a.alignment(text, trace).values()))

    u = edges(draft(), [x, y])
    w = edges(draft(True), [y, x])
    v = edges(draft(), [y, x])
    other = edges(draft(), [y, ["v", 0]])
    assert a.identity(u, w) == "same"
    assert a.identity(u, v) == "reversed"
    assert a.identity(u, other) == "different"
    assert a.identity(None, None) == "neither"
    assert a.identity(u, None) == "recipient"
    assert a.identity(None, v) == "donor"
    truth = {a.pred.pair(x, y): ("gather", tuple(y), 1.4, 210)}
    assert a.assess(truth, w, D) == "ok"
    assert a.assess(truth, u, ["seam_equal", A, B]) == "kind"
    assert a.assess(truth, v, D) == "side"
    assert a.assess(truth, u, ["gather", B, A, 1.419]) == "ok"
    assert a.assess(truth, u, ["gather", B, A, 1.421]) == "value"
