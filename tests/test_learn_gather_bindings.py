import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
pytest.importorskip("torch")
from learn_gather_bindings import bind, compile_plan, features, resolve


def test_no_transitive_chains():
    assert len(set(bind(3, [0.98, 0.1, 0.99], 0.95))) == 3
    assert len(set(bind(3, [0.95, 0.99, 0.99], 0.95))) == 1
    with pytest.raises(ValueError):
        bind(2, [float("nan")], 0.5)


def test_sharing_is_editable():
    x = [
        0,
        ["gather", 1, 1.2],
        ["ease", 1, 0.04],
        ["gather", 0, 1.6],
        ["gather", 1, 2.5],
    ]
    a = compile_plan(x, [4, 4, 3])
    assert a["values"] == [1.4, 2.5]
    a["values"][0] = 1.25
    assert resolve(a) == [0, ["gather", 1, 1.25], x[2], ["gather", 0, 1.25], x[4]]
    assert x[1][2] == 1.2


def test_incidence_invariant():
    def make(a, b, rotate, swap):
        obj = {
            "meta": {},
            "panels": [
                {"name": p, "edges": [0] * n, "verts": [1] * n}
                for p, n in [(a, 4), (b, 5)]
            ],
            "stitches": [
                [[a, (i + rotate) % 4], [b, (i + rotate) % 5], i % 2] for i in range(4)
            ],
        }
        codes = [
            ["gather", int(swap) ^ (i % 2), 1.2 + 0.1 * rotate] for i in range(3)
        ] + [0]
        if swap:
            obj["panels"].reverse()
            for s in obj["stitches"]:
                s[0], s[1] = s[1], s[0]
        return features(obj, codes)[1]

    x = make("front", "back", 0, False)
    assert x.shape == (3, 62)
    np.testing.assert_array_equal(x, make("x", "q", 3, True))
