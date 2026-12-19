import pytest
from program_relabeling import incidence, solve


def test_different_types_and_reversed_darts():
    a, b = ("p", 0), ("p", 1)
    truth = {(a, b): ("gather", a, 1.5, 150)}
    methods = {
        "pass": {(a, b): ["gather", b, a, 1.52]},
        "miss": {(a, b): ["gather", b, a, 1.54]},
        "type": {(a, b): ["seam_equal", b, a]},
    }
    z = solve([(a, b)], methods, truth)["methods"]
    assert z["pass"]["edits"] == [0, 0, 0]
    assert z["miss"]["edits"] == [0, 0, 1]
    assert z["type"]["edits"] == [1, 1, 1]
    with pytest.raises(ValueError):
        incidence([(a, b), (b, ("x", 4))])


def test_two_parallel_stitches_cannot_share_an_assignment():
    a, b = ("p", 0), ("q", 0)
    c, d = ("p", 1), ("q", 1)
    x, y = ("q", 2), ("q", 3)
    links = [(a, b), (c, d), (x, y)]
    truth = {
        (a, b): ("gather", a, 1.5, 150),
        (c, d): ("gather", c, 1.2, 150),
        (x, y): ("seam_equal", x, None, 80),
    }
    right = {
        (a, b): ["gather", a, b, 1.2],
        (c, d): ["gather", c, d, 1.5],
        (x, y): ["seam_equal", x, y],
    }
    z = solve(
        links,
        {
            "ok": right,
            "same": {**right, (a, b): ["gather", a, b, 1.5]},
            "reverse": {**right, (a, b): ["gather", b, a, 1.2]},
        },
        truth,
    )["methods"]
    assert z["ok"]["edits"] == [0, 0, 0]
    assert z["same"]["edits"] == [0, 0, 1]
    assert z["reverse"]["edits"] == [0, 1, 1]
    assert (
        solve(links, {"m": right}, truth, 0)["methods"]["m"]["reason"] == "unresolved"
    )


def test_consistent_panel_swap_is_allowed():
    a, b = ("p", 0), ("q", 0)
    truth = {(a, b): ("ease", a, 0.05, 105)}
    z = solve([(a, b)], {"m": {(a, b): ["ease", b, a, 0.05]}}, truth)
    assert z["methods"]["m"]["reason"] == "possible"
    assert z["methods"]["m"]["maps"][2] == {"q": "p", "p": "q"}
