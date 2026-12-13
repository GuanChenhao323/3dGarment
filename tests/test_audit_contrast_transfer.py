import json

import pytest
from audit_contrast_transfer import ARMS, observe, summarize


class Edge:
    def __init__(self, n):
        self.n = n

    def length(self):
        return self.n


class Pattern:
    def __init__(self, b):
        self.b = b

    def edge(self, k):
        return Edge(120 if k[0] == "a" else self.b)


def test_request_and_actual_on_frozen_match():
    a, b = ("a", 0), ("b", 0)
    truth = [("gather", a, b, 2.0)]
    p = Pattern(65)
    assert observe(p, None, truth, truth) == [[0, 1, 0, 0, 0]]
    assert observe(p, Pattern(60), truth, [("gather", b, a, 2.0)]) == []
    assert observe(p, Pattern(60), truth, [("gather", a, b, 1.5)]) == [
        [0, 0, 20000, 1, 0]
    ]


def test_record_replay():
    truth = [("gather", ("a", 0), ("b", 0), 2.0)]
    r = observe(Pattern(65), Pattern(60), truth, truth)
    assert json.loads(json.dumps(r)) == r


def test_pairing_and_net():
    obs = {m: [(1, 0, 5000, 1, 0), (2, 1, 1000, 0, 1)] for m in ARMS}
    obs["within"] = [(1, 1, 400, 0, 0), (2, 1, 200, 1, 1)]
    rows = [{"rank": 1, "unseen": 1, "obs": obs}]
    res = summarize(rows)
    assert res["summary.csv"][0]["both"] == 0
    assert res["summary.csv"][3]["both"] == 1
    a, b, c = res["pairs.csv"][:3]
    assert a["delta"] == 500000 and b["delta"] == -2700
    assert c["delta"] == 0 and c["better"] == c["worse"] == 1
    obs["within"].reverse()
    with pytest.raises(ValueError, match="Changed seam"):
        summarize(rows)
