import torch
from grade_edit_support import CAPS, demands, support
from predict_edit_mass import mass


def test_demand_is_directional_and_gathers_are_protected():
    a, b = ("a", 0), ("b", 0)
    assert demands([["seam_equal", a, b]], {a: 100, b: 103}, 0) == []
    lens = {a: 100, b: 109}
    assert demands([["seam_equal", a, b]], lens, 0) == [(0, 1, 109, 100)]
    assert demands([["gather", a, b, 1.2]], lens, 0) is None
    assert demands([], lens, 1) is None
    assert support([], [])["main"] and not support([], None)["main"]


def test_credible_side_with_inadequate_amount_and_multiple_seams():
    x = [0.0] * len(CAPS)
    y = x.copy()
    y[0] = 0.1
    y[-1] = 0.87
    r = [(0, 1, 110, 100)]
    assert support([[x, y]], r) == {"main": 0, "strict": 0, "loose": 1, "side": 1}
    y[0] = 0
    y[-1] = 0.97
    assert support([[x, y]], r)["main"]
    assert not support([[x, y], [x, y]], r + [(1, 1, 110, 100)])["main"]
    assert not support([[x, y]], [(0, 1, 120, 100)])["loose"]
    assert not support([[x, y]], [(0, 0, 110, 100)])["side"]


def test_use_joint_probability_with_five_roles():
    vals = mass((torch.zeros(1, 5), torch.zeros(1, 2, len(CAPS)), None))
    assert abs(sum(vals[0][0]) - 0.2) < 1e-8


def test_identical_graph_edits_do_not_create_multiple_votes():
    from audit_edit_support import compare

    a = {
        "graph": "a",
        "edits": [{"approvals": {"interval_main": 1, "base": 0}, "allowed": 1}],
    }
    b = {**a, "graph": "b"}
    c = {**a, "graph": "c"}
    result = compare([a, a, b, c], "base")
    assert result["positive"] == 3
    assert result["better_parents"] == 4
    assert result["max_gains"] == 2
    assert result["sign_p_ppm"] == 250000
