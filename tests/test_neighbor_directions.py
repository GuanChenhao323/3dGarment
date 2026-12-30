from pathlib import Path

import pytest


def test_neighbor_directions(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from experiments.structure import grade_neighbor_gather_readout as g

    assert g.pred.queries([2, 10], [5, 9]) == (([5, 9], [0, 11]), 1)
    assert g.pred.queries([12, 8], [10, 10]) == (([10, 10], [14, 6]), 0)
    a, b = ["p", 3], ["q", 0]
    x, y = ["left", 0], ["right", 3]
    labels = {g.pair(x, y): ("gather", tuple(y), 1.5, 120.0)}
    links = [{"source": "gt_match", "stitch": 0, "gt": [x, y], "type": "gather"}]
    stitches = [[a, b, 1]]
    ops = [["gather", b, a, 1.5]]
    assert g.hits(stitches, links, labels, ops) == [0]
    assert not g.hits(stitches, links, labels, [["gather", a, b, 1.5]])
    assert not g.hits(stitches, links, labels, [["gather", b, a, 1.54]])
    base = {"matched": 1, "complete": 1, "kind": 1, "side": 1}
    item = {"variants": {"emitted": {"operations": ops}}}
    rec = {
        "peak_um": 8000,
        "moved": 1,
        "gathers": 1,
        "failed": 0,
        "clipped": 0,
        "ops": {
            "context": ops,
            "reverse": [["gather", b, a, 1.6]],
            "contour": [["gather", b, a, 1.55]],
        },
    }
    z = g.compare(rec, base, item, labels, stitches, links, "emitted")
    assert z["context"]["full_rule"] == 1 and z["contour"]["full_rule"] == 0
    rec["ops"]["reverse"] = [["gather", a, b, 1.6]]
    with pytest.raises(ValueError):
        g.compare(rec, base, item, labels, stitches, links, "emitted")
