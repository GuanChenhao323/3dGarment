import copy
import sys
from pathlib import Path

import pytest

from tests.test_edge_program import sample

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from probe_mate_length import execute, fit, neighbors, observations, predict, score


def test_second_geometry_and_rules_never_enter_prefix():
    obj = sample("program")
    other = copy.deepcopy(obj)
    other["panels"][1]["verts"][1][0] += 75
    other["panels"][1]["edges"][2] = ["quad", [0, 30]]
    other["relations"] = [0] * 3
    x, y = zip(*observations(obj), strict=True)
    z, w = zip(*observations(other), strict=True)
    assert x == z and y != w
    table = fit([obj])
    assert [predict(table, t) for t in x] == [predict(table, t) for t in z]
    assert predict(table, x[-1])[0] == {"copy": 100, "direct": 100, "inferred": 125}
    assert score(table, x[-1], y[-1])["declared_hit"] == 0


def test_ease_interval_and_direction_reversed():
    obj = sample("program")
    obj["panels"].reverse()
    x, y = list(observations(obj))[-1]
    assert x.first == "b" and y.first_long
    assert execute(125, y.kind, y.first_long, y.factor) == 100
    assert execute(100, "ease", False, 0.08) == pytest.approx(104)
    assert execute(104, "ease", True, 0.08) == pytest.approx(100)
    assert score({}, x, y)["typed_supported"] == 0
    assert predict({}, x)[0]["inferred"] == 100


def test_nearest_and_no_forward_visibility_for_self_seams():
    obj = sample("program")
    x, y = next(observations(obj))
    obj["stitches"] = [[["a", 0], ["a", 1], 1]]
    obj["meta"]["n_stitches"] = 1
    obj["relations"] = [0]
    assert list(observations(obj)) == []
    table = {x[:2]: [(i, y) for i in range(120)]}
    level, vals = neighbors(table, x)
    assert level == 2 and len(vals) == 31


def test_zero_lengths_keep_validation_denominator_and_skip_undefined_training_ratios():
    from collections import Counter

    obj = sample("program")
    for p in obj["panels"]:
        p["verts"][0] = p["verts"][1]
    stats = Counter()
    table = fit([obj], stats)
    assert stats == {"zero_target": 1, "zero_anchor": 1, "cross_panel": 3}
    x, y = next(observations(obj))
    assert neighbors(table, x)[1]
    d = score(table, x, y)
    assert d["n"] == d["zero_anchor"] == d["zero_target"] == 1
