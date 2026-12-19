from types import SimpleNamespace

import numpy as np
from shared_targets import (
    contrast,
    inventory,
    physical,
    request,
    stage,
    strict,
    summary,
)


def hit(**values):
    return {
        **dict.fromkeys(("remap", "length", "role", "amount", "own", "raw"), True),
        **values,
    }


def test_reference_side_and_failure_order():
    s = SimpleNamespace(a=("x", 3), b=("y", 5))
    link = {"gt": [["y", 0], ["x", 2]], "type": "gather"}
    assert request(("gather", ("x", 2), 1.2, 40), link, s) == ["gather", s.b, s.a, 1.2]
    assert stage(None) == "missing"
    assert stage(hit(remap=False, role=False)) == "remap"
    assert stage(hit(length=False, role=False)) == "length"
    assert stage(hit(amount=False, own=False)) == "amount"
    assert physical(hit(role=False)) and not strict(hit(role=False))


def test_reference_partition_and_deltas():
    ts = [
        {"G": a, "E": b}
        for a, b in [
            (hit(), None),
            (None, hit()),
            (None, None),
            (hit(amount=False), hit()),
            (hit(), hit(remap=False)),
        ]
    ]
    assert inventory(ts, "all") == {
        "group": "all",
        "n": 5,
        "both": 2,
        "geometry": 1,
        "program": 1,
        "neither": 1,
    }
    assert summary(ts, "E", "all")["pass"] == 2
    z = [{"targets": ts, "complete": False}]
    out = contrast(z, "G", strict, "all", np.ones((3, 1)))
    assert (
        out["gain"]
        == out["loss"]
        == out["exclusive_emitted"]
        == out["exclusive_control"]
        == 1
    )
    assert out["delta"] == 0
    shared = contrast(z, "G", physical, "common", np.ones((3, 1)))
    assert shared["n"] == 2 and shared["points"] == -50
