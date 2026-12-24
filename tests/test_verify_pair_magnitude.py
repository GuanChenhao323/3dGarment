from types import SimpleNamespace

import pytest

from experiments.structure import verify_pair_magnitude as s


def test_order_and_actual_donor():
    a, b = ("a", 0), ("b", 1)
    rel = SimpleNamespace(type="gather", args={"a": b, "b": a, "r": 1.25})
    assert s.target_ratio(rel, a, b) == s.predicted_ratio(["gather", 1, 1.25]) == 0.8
    assert s.target_ratio(rel, b, a) == 1.25
    rel.type = "ease"
    assert s.target_ratio(rel, a, b) == 1.0
    with pytest.raises(ValueError):
        s.target_ratio(rel, a, ("b", 0))


def test_norm_and_direction_alias():
    expected = [s.goals(6, 8, 1, 0.75, 10)]
    entries = {k: {"goal": [list(v)]} for k, v in expected[0].items()}
    entries["global"] = {"owner": "both"}
    entries["project"] = {"owner": "both"}
    assert s.check(entries, expected) < 1e-12
    entries["both"]["goal"][0].reverse()
    with pytest.raises(ValueError, match="Length goal"):
        s.check(entries, expected)


def test_projection():
    row = s.goals(130, 90, 1.5, 1, 200)
    assert row["project"] == (110, 110)
    assert row["predicted"][0] == 1.5 * row["predicted"][1]
    assert row["direction"][0] == row["direction"][1]
    assert row["direction"] != row["project"]
