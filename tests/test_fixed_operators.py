from pathlib import Path

import pytest


def test_fixed_operators(monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from experiments.structure.fixed_operation_requests import partition, prior, tables

    a, b = ["p000", 1], ["p001", 3]
    eq = ["seam_equal", a, b]
    left = ["gather", a, b, 1.4]
    right = ["gather", b, a, 1.5]
    assert partition(left, left, ["gather", a, b, 2.0]) == "agree"
    assert partition(left, eq, ["seam_equal", b, a]) == "agree"
    assert partition(left, left, right) == "aligned_only"
    assert partition(left, right, left) == "mode_only"
    assert partition(eq, right, left) == "neither"
    with pytest.raises(ValueError):
        partition(eq, left, ["gather", b, ["p000", 2], 1.5])

    # Address 0 improves, address 1 deteriorates. No net design gain.
    sample = {
        "target": 2,
        "issued": 2,
        "complete": 1,
        "kinds": ["gather", "seam_equal"],
        "roles": ["aligned_only", "mode_only"],
        "bad": {k: [0] if k != "operation" else [1] for k in prior.ARMS},
    }
    partial = {
        "target": 1,
        "issued": 0,
        "complete": 0,
        "roles": [],
        "kinds": [],
        "bad": {k: [] for k in prior.ARMS},
    }
    res = tables([sample, partial])
    assert all(v["whole"] == 0 for v in res["fixed_operation_requests.csv"])
    v = res["fixed_operation_pairs.csv"][0]
    assert (
        v["support"] == 2 and v["designs"] == v["gain"] == v["loss"] == v["tied"] == 1
    )
    assert res["fixed_operation_gate.csv"] == [
        {"image": 0, "mode": 0, "correct": 1, "retain": 1, "mechanism": 0}
    ]
