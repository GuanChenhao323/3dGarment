"""Guard chronology and quality tests for the corrected gravity trajectories."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.assembly.gravity_zones import Filter, classify, tables


def test_filter_rejects_changed_prefix(monkeypatch):
    x = np.ones((3, 3), dtype=np.float32)
    f = Filter({"steps": [{}]})
    monkeypatch.setattr(f, "hits", lambda p: set())
    f.initialize(SimpleNamespace(inv_mass=np.ones(3)), x)
    with pytest.raises(ValueError, match="Prefix step"):
        f.accept(x)


def example(**changes):
    ok = {
        "gap": 0.1,
        "converged": True,
        "pairs": 0,
        "retained": True,
        "below": False,
        "peak": 2.5,
        "strain": 0.01,
        "depth": 0.0,
    }
    return {
        "initial": 0,
        "steps": [{"whole": 0, "moved": 1}],
        "base": {**ok, "pairs": 1},
        "final": {**ok, **changes},
    }


def test_clear_but_fallen_and_unclosed():
    assert classify(example(), "final") == (True, True, True)
    assert classify(example(peak=3.001), "final") == (True, True, False)
    assert classify(example(gap=0.201), "final") == (True, False, False)
    for case in (
        example(converged=False),
        example(pairs=1),
        example(retained=False),
        {"initial": 2},
        {"failure": "timer", "initial": 0},
    ):
        assert not any(classify(case, "final"))
    case = example()
    case["steps"][0]["whole"] = 1
    assert not any(classify(case, "final"))


def test_mixed_pairs_do_not_drop_failures():
    rows = [
        {
            "winner": "emitted" if j < 5 else "procedure",
            "emitted": example(),
            "procedure": example(peak=7.0),
        }
        for j in range(7)
    ]
    rows[0]["emitted"] = {"initial": 1}
    rows[1]["procedure"] = {"initial": 0, "failure": "time_cap"}
    result = tables(rows)["gravity_zones.csv"]
    assert all(r["n"] == 7 for r in result)
    final = {r["group"]: r for r in result if r["method"] == "final"}
    assert final["emitted"]["closed"] == 6
    assert final["procedure"]["failed"] == 1
    assert final["verified"]["closed"] == 4
    assert final["unverified"]["closed"] == 2
