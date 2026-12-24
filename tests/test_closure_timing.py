import pytest

from experiments.structure.closure_timing import entry, policies


def test_interventions_only_correct_amounts_given_correct_role_and_side():
    edges = [(["a", i], ["b", i], 1) for i in range(5)]
    rules = [["gather", 0, 1.3], ["gather", 1, 1.2], 0, ["gather", 0, 1.1], 0]
    truth = [["gather", ("a", i), ("b", i), 1.4] for i in range(3)] + [
        ["seam_equal", ("a", 3), ("b", 3)],
        ["ease", ("b", 4), ("a", 4), 0.05],
    ]
    r = policies(edges, rules, truth)
    assert r["amount"] == [["gather", 0, 1.4], *rules[1:]]
    assert r["gather"] == [["gather", 0, 1.4]] * 3 + [0, 0]
    assert r["full"] == r["gather"][:-1] + [["ease", 1, 0.05]]
    with pytest.raises(ValueError):
        policies(edges, rules, truth[::-1])


def test_identical_closures_share_diagnostic_projection_only():
    r = {
        "entries": {"predicted": {"solved": 1, "initial": 2}},
        "owners": {"amount": "predicted", "predicted": "predicted"},
        "baseline": 3,
    }
    assert entry(r, "baseline") == {"solved": 3, "initial": 2}
    assert entry(r, "late") == entry(r, "amount") == {"solved": 1, "initial": 2}
