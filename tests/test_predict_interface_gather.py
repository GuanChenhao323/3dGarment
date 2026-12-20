import numpy as np
import pytest
from predict_interface_gather import fill, grouped, predict


def test_separate_direction_drop_unrelated_operations():
    a, b = ["a", 1], ["b", 3]
    ops = [
        ["gather", a, b, 1.5],
        ["gather", ["a", 2], ["b", 4], 1.5],
        ["gather", b, a, 1.25],
        ["ease", a, b, 0.01],
    ]
    assert grouped(ops) == {("a", "b"): [1.5, 1.5], ("b", "a"): [1.25]}


def test_longest_receiver_controls_joint_hit():
    values = np.array([1.2, 1.6, 1.8])
    w = np.array([0.1, 0.1, 0.8])
    a = predict(values, w, [150, 5], [1.3, 1.4])
    b = predict(values, w, [150], [1.35])
    assert a == b
    assert abs(a["shared"] - 1.8) * 150 / 1.8 <= 3.0000001
    assert abs(a["rotate"] - 1.2) * 150 / 1.2 <= 3.0000001
    with pytest.raises(ValueError):
        predict(values, w + 1, [2], [1.1])


def test_pooled_once_and_fallback_to_individual_emissions():
    plans = {
        1: {
            i: {"values": {"shared": v}, "length": 100, "raw": v}
            for i, v in enumerate([1.2, 1.5, 1.3, 1.8])
        }
    }
    obs = [(i, 1.4) for i in range(10)]
    fill(
        plans,
        {"a": obs, "b": obs[:9]},
        {"a": [(1, [0, 1])], "b": [(1, [2, 3])]},
        np.eye(10),
        np.ones((1, 10)),
    )
    r = list(plans[1].values())
    assert r[0]["values"] == r[1]["values"]
    assert [v["values"]["shared"] for v in r[2:]] == [1.3, 1.8]
    assert [v["support"] for v in r] == [10, 10, 9, 9]
