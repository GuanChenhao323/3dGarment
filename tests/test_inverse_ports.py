import pytest

from experiments.structure.inverse_ports import classify, endpoints, rewired


def test_rewire_updates_count_without_altering_source():
    original = {
        "meta": {"n_panels": 1, "n_stitches": 2},
        "panels": [{}],
        "stitches": [],
    }
    new = rewired(original, [(("x", 0), ("x", 1), 1)])
    assert new["meta"]["n_stitches"] == 1 and original["meta"]["n_stitches"] == 2
    assert new["panels"] is original["panels"]
    assert new["stitches"] == [[["x", 0], ["x", 1], 1]]


def test_pairing_or_membership():
    a, b, c, d = [("p", j) for j in range(4)]
    correct = [(a, b, 0), (c, d, 1)]
    inverse = {x: x for x in [a, b, c, d]}

    def run(st):
        return classify({"p": 4}, st, correct, {"p": "p"}, inverse)

    assert run(correct) == ("complete", None)
    assert run([(a, c, 0), (b, d, 1)]) == ("partners", correct)
    assert run([(a, b, 0)]) == ("membership", correct)
    with pytest.raises(ValueError):
        endpoints([(a, b, 0), (a, c, 0)])


def test_missing_inputs_precede_pairing():
    target = [(("u", 1), ("u", 2), 0)]
    for size, panels, label in (
        (3, {}, "missing_panel"),
        (1, {"u": "p"}, "capacity"),
        (3, {"u": "p"}, "assignment"),
    ):
        assert classify({"p": size}, [], target, panels, {}) == (label, None)
