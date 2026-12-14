"""Donor equivariance, supervision isolation and fallback behavior."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import pytest

pytest.importorskip("torch")
import math

from fit_stitch_address_table import addresses, predict, swap, vote


def obj(a, b, reverse=False):
    x = [[a, 0], [b, 1]]
    return {
        "panels": [{"name": a, "edges": [0] * 4}, {"name": b, "edges": [0] * 3}],
        "stitches": [[*(x[::-1] if reverse else x), 0]],
    }


def test_named_and_anonymous_swaps():
    p = obj("a", "b")
    _, keys, rev, _ = next(addresses(p))
    assert rev == 1
    tables = [{k: [[1, 0.04], [4, 1.6]]} for k in keys]
    tables[2][keys[2]] = [[2, 0.04], [3, 1.6]]
    for a, b, ix in (("a", "b", 0), ("z", "c", 2)):
        for rev in (False, True):
            q = obj(a, b, rev)
            q["relations"] = ["untrusted"]
            answers, count = predict(q, tables)
            assert count[ix] == sum(count) == 1
            assert answers == {
                "length": [["ease", int(rev), 0.04]],
                "procedure": [["gather", int(not rev), 1.6]],
            }
    tables[0].clear()
    assert predict(p, tables)[1] == [0, 1, 0, 0]
    p["panels"][0]["edges"].pop()
    assert predict(p, [{}, {}, tables[2]]) == (
        {"length": [0], "procedure": [0]},
        [0, 0, 0, 1],
    )


def test_vote():
    assert [swap(i) for i in range(5)] == [0, 2, 1, 4, 3]
    assert vote([(0, 0), (4, math.log(1.5))]) == [0, 0]
    assert vote([(1, math.log(1.02)), (1, math.log(1.08)), (0, 0)])[1] == pytest.approx(
        math.sqrt(1.02 * 1.08) - 1
    )
    assert vote([(3, math.log(1.8))])[1] == pytest.approx(1.8)


def test_canonical_order_only_for_the_equality_control(monkeypatch):
    import json
    from types import SimpleNamespace

    import project_stitch_addresses as projector

    left, right = ["z", 0], ["a", 1]
    p = SimpleNamespace(stitches=[SimpleNamespace(a=left, b=right)], panels={})
    monkeypatch.setattr(projector, "parse_output", lambda *args: (p, None, None))
    monkeypatch.setattr(
        projector, "expand", lambda g, codes: [["seam_equal", left, right]]
    )
    monkeypatch.setattr(projector, "solve_local", lambda p, ops: p)
    monkeypatch.setattr(projector, "displacement", lambda p, q: 0)
    out = projector.draw(json.dumps(obj("z", "a")), "geometry", [{}, {}, {}])
    seq = out["variants"]
    assert seq["equal"]["operations"] == [["seam_equal", ("a", 1), ("z", 0)]]
    assert seq["length"]["operations"] == [["seam_equal", left, right]]
    assert seq["procedure"] == {"owner": "length"}


def test_reconciliation_rejects_changed_controls():
    from copy import deepcopy

    from reconcile_stitch_addresses import compare

    equal = {
        "operations": [["seam_equal", ["z", 0], ["a", 1]]],
        "vertices": {"a": [[0.0, 0.0]]},
        "status": "ok",
    }
    before = {
        "coverage": [1, 0, 0, 0],
        "variants": {
            "equal": equal,
            "length": equal,
            "procedure": equal,
            "emitted": equal,
        },
    }
    after = deepcopy(before)
    after["variants"]["equal"] = {
        **equal,
        "operations": [["seam_equal", ["a", 1], ["z", 0]]],
        "vertices": {"a": [[0.0, 1.0]]},
    }
    assert compare(before, after) == 1
    after["variants"]["procedure"] = {"owner": "equal"}
    with pytest.raises(ValueError, match="Changed control"):
        compare(before, after)
