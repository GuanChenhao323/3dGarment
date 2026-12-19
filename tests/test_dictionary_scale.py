import math
from itertools import pairwise

import numpy as np
from audit_dictionary_scale import Scale, quantize
from dictionary_support import Samples

from tests.test_plan_evidence_tables import read


def test_grid_minimax():
    a, b = math.log(1.1), math.log(3)
    for n in (7, 24):
        cuts = np.linspace(a, b, n + 1)
        centers = quantize(a, b, n)
        for (left, right), c in zip(pairwise(cuts), centers, strict=True):
            assert left < c < right
            assert math.isclose(
                math.exp(c - left) - 1, 1 - math.exp(c - right), abs_tol=1e-14
            )
            assert math.isclose(
                math.exp(c - left) - 1, math.tanh((b - a) / (2 * n)), abs_tol=1e-14
            )


def test_combined_acceptance_requires_one_shared_value():
    obs = np.log(np.array([[1.2, 1.2, 1], [1.6, 1.6, 1], [1.9, 1.9, 1]]))
    menu = Scale(Samples(([5, 6, 0], obs[1], 3), list(enumerate(obs))))

    def req(a, b, length):
        return [
            ("gather", 0, a, length),
            ("gather", 1, b, length),
            ("seam_equal", 0, None, 100),
        ]

    assert menu.choose(req(1.23, 1.77, 100))[0] == 0
    assert menu.choose(req(1.23, 1.23, 100))[0] > 0
    k, w = menu.choose(req(1.4321, 1.4321, 5000))
    assert k == 1
    assert w["log"][0] == w["log"][1] and w["log"][2] == 0
    assert menu.choose(req(2.1, 2.1, 100))[0] == 0


def test_nested_scale_scores():
    old = {(r["support"], r["mode"]): r for r in read("typed_dictionary_numbers")}
    rows = read("dictionary_scale")
    d = {(r["support"], r["mode"], r["policy"]): r for r in rows}
    assert len(rows) == len(d) == 40
    for (s, k, v), r in d.items():
        b = old[s, k]
        assert r["unknown"] == 0 and r["n"] == b["n"]
        assert r["vector"] == b["vector"] == r["both"] + r["loss"]
        assert r["available"] == r["both"] + r["gain"]
        assert r["available"] <= r["independent"] == b["range"]
        assert d[s, k, "median"]["available"] == b["median"]
        assert d[s, k, "shared"]["loss"] == 0
        values = [
            d[s, k, m]["available"] for m in ("median", "bits3", "bits5", "shared")
        ]
        assert sorted(values) == values
        assert d[s, "exact", v]["available"] <= d[s, "sewn", v]["available"]


def test_scale_figure():
    from xml.etree import ElementTree

    from plot_dictionary_scale import ROOT, figure

    data = (ROOT / "paper" / "dictionary_scale.svg").read_bytes()
    assert data == figure().encode("utf8")
    assert ElementTree.fromstring(data).tag.endswith("svg")
