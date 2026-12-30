import itertools
from pathlib import Path

import numpy as np
import pytest


def test_separation_by_exhaustion(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    pytest.importorskip("torch")
    from propose_bundle_graphs import Search

    from experiments.structure import all_layout_rivals as study

    keys = [(k,) for k in "abc"] + [(k, k) for k in "abc"]
    s = Search(keys, [[(), (1, 1, 0)]] * 3 + [[(), ((0, 1, 0),)]] * 3)
    z = np.array([0.0, 1.0, 0.0, -0.1, 0.0, -1.6] * 2)
    base = s.offsets[:-1] + [1, 0, 0, 1, 0, 0]
    allplans = [
        s.offsets[:-1] + list(p) * 2
        for p in itertools.product([0, 1], repeat=3)
        if any(p)
    ]
    for n in (1, 2, 3):
        t = ({k: 3 for k in "xyz"[:n]}, [((k, 0), (k, 1), 0) for k in "xyz"[:n]])
        for b in (0, 0.5, 1.0):
            best = max(
                min(
                    z[y].sum() - z[x].sum() + 2 * b * np.sum(x != y)
                    for x in allplans
                    if np.any(x != y)
                )
                for y in allplans
                if (y - s.offsets[:-1]).sum() == 2 * n
            )
            for stage in ("oriented", "incidence"):
                v = study.separate(s, z, s.ind, base, t, stage, b)
                assert v["status"] == ("strict" if best > 0 else "excluded")
                if n == 3 and b == 0.5:
                    assert v["rounds"] and v["rounds"][0]["margin_micro"] < 0
    assert study.separate(s, z, s.ind, base, t, "incidence", 0.8)["reason"] == "tie"
    assert (
        study.separate(s, z, s.ind, base, t, "incidence", 0.5, cap=1)["reason"]
        == "round_limit"
    )
