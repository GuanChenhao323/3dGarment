"""Round trips, optional masks and consistency against exhaustive decoding."""

from itertools import product

import numpy as np
import pytest
from anonymous_pattern import plan
from boundary_bundles import compile_actions, encode
from decode_boundary_bundles import Decoder


def test_round_trip_parallel_dart():
    stitches = [
        [["p001", 1], ["p000", 0], 1],
        [["p000", 1], ["p001", 0], 0],
        [["p001", 3], ["p001", 2], 0],
    ]
    obj = {
        "panels": [{"name": f"p{i:03d}", "edges": [0] * 4} for i in range(2)],
        "stitches": stitches,
    }
    q = encode(obj)
    assert plan(compile_actions(q))[1] == sorted(stitches)
    obj["stitches"].append(stitches[0])
    with pytest.raises(ValueError):
        encode(obj)
    del q["p000", "p001"]
    with pytest.raises(ValueError):
        compile_actions(q)


def test_optimum():
    keys = [("a",), ("b",), ("a", "b"), ("a", "a")]
    vocab = [
        [(), (1, 0, 0), (1, 1, 1)],
        [(), (0, 1, 0), (1, 0, 0)],
        [(), ((0, 1, 0),), ((0, 0, 3),)],
        [(), ((1, 2, 0),)],
    ]
    model = Decoder(keys, vocab)
    rng = np.random.default_rng(315)
    for _ in range(12):
        z = rng.normal(size=model.groups.shape)
        out = model.decode(z)
        solutions = []
        for ids in product(*(range(len(s)) for s in vocab)):
            d = {k: s[i] for k, s, i in zip(keys, vocab, ids, strict=True)}
            try:
                compile_actions(d)
            except ValueError:
                continue
            solutions.append((sum(z[model.offsets[:-1] + ids]), ids))
        assert tuple(out["joint"]["picks"]) == max(solutions)[1]
        assert out["joint"]["mismatch"] == 0
        if "actions" in out["fixed"]:
            assert out["fixed"]["picks"][:2] == out["independent"]["picks"][:2]


def test_stranded_opening():
    d = Decoder([("a",), ("a", "a")], [[(), (1, 1, 1), (1, 1, 0)], [(), ((0, 1, 0),)]])
    v = d.decode([0, 4, 2, 0, 5])
    assert "failure" in v["independent"]
    assert v["fixed"]["mismatch"] == 1
    assert v["joint"]["picks"] == [2, 1]
    assert v["fixed"]["actions"] == v["joint"]["actions"]
