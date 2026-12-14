import json
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from close_exhausted_prefix import estimate, recover, truncate

from sewable.gen.stitch_program import compact


def test_nearest():
    counts = {
        (5, 3): Counter({1: 2, 2: 2}),
        (5, 2, 2): Counter({2: 10}),
        (4, 2): Counter({3: 2}),
    }
    assert estimate((5, 3), counts) == (1, 0, 4)
    assert estimate((5, 2), counts) == (1, 1, 6)
    assert estimate((5, 2, 3), counts) == (2, 1, 10)


def sample(n):
    return {
        "meta": {"units": "mm", "n_panels": 1, "n_stitches": 3, "compact_mirror": 0},
        "panels": [
            {
                "name": "x",
                "verts": [[j, j] for j in range(n)],
                "edges": [["line"]] * n,
                "place": [0] * 6,
            }
        ],
        "stitches": [[["x", 0], ["x", 1], 0], [["x", 2], ["x", 3], 1]],
    }


@pytest.mark.parametrize("n", [4, 5])
@pytest.mark.parametrize("arm", ["geometry", "program"])
def test_only_exhausted(n, arm):
    g = sample(n)
    stat = {"phase": "join", "dead_end": True, "complete": False}
    raw = compact(g)[:-2] + ","
    v = recover(arm, raw, stat, {(n,): Counter({1: 1})})
    assert v["exhausted"] and v["header"] == 3
    for m, l in (("capacity", 2), ("vote", 1)):
        x = json.loads(v[m])
        assert x["panels"] == g["panels"] and x["stitches"] == g["stitches"][:l]
        assert x["meta"]["n_stitches"] == l and "relations" not in x
    assert "vote" not in recover(arm, raw, {**stat, "dead_end": False}, {})
    assert "vote" not in recover(arm, compact(sample(6))[:-2] + ",", stat, {})
    with pytest.raises(ValueError):
        truncate(g, 3)


def test_leave_complete():
    g = sample(4)
    stat = {"phase": "done", "dead_end": False, "complete": True}
    r = recover("geometry", truncate(g, 2), stat, {})
    assert not r["exhausted"] and "capacity" not in r
