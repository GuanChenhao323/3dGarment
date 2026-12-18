import csv
from pathlib import Path

import pytest
from direct_balance_controls import assign
from fit_edge_balance import role
from predict_edge_balance import reconstruct
from program_ease_edit_tables import extra
from program_ease_edits import attempts, oracle, replace
from screen_panel_edits import accepts, proposals

from sewable.core.geometry import Arc, Line
from sewable.core.pattern import Panel, Pattern, Stitch
from sewable.gen.stitch_program import compact


def read(stem):
    with (Path(__file__).resolve().parents[1] / "reports" / (stem + ".csv")).open(
        encoding="utf8"
    ) as f:
        return list(csv.DictReader(f))


def test_zero_and_upper_construction():
    a, b = ["a", 1], ["b", 2]
    key = compact([a, b])
    emit = ["ease", b, a, 0.2]
    cmd = role(emit)
    result = assign(
        key,
        {
            "lengths": {"raw": [100, 100], "direct": reconstruct(100, cmd[1] / 10)},
            "emitted": cmd,
            "other": 5,
        },
        emit,
        ["ease", b, a, 0.1],
        emit,
        ["ease", a, b, 0.3],
    )
    z = result["variants"]
    assert result["compatible"] == result["changed"] == 1
    assert z["emitted"]["lengths"][1] > 100
    assert z["ease_floor"]["op"] == emit and z["ease_floor"]["lengths"] == [100, 100]
    assert z["hybrid"]["op"][-1] == 0.1
    assert z["shift"]["lengths"][1] < 100
    assert oracle({key: ["ease", b, 0.2, 100]}) == [emit]


def test_ease_monotonic():
    a, b = ["a", 0], ["b", 0]
    ops = [["ease", a, b, 0.1], ["gather", ["a", 2], ["b", 2], 2]]
    for n in (90, 97, 100, 103, 110, 118):
        lens = {("a", 0): n, ("b", 0): 100, ("a", 2): 200, ("b", 2): 100}
        assert accepts(ops, lens) >= accepts(replace(ops), lens)
        assert accepts(replace(ops, True), lens) == (90 <= n <= 103)
    with pytest.raises(ValueError):
        extra([{"approvals": {"k": 0, "k_plain": 1}, "allowed": 1}], "k")


def test_zero_axis_and_ordinary_proposals():
    panels = {}
    for k in ("a", "b"):
        xy = [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]]
        ep = [(0, 1), (1, 2), (2, 3), (3, 0)]
        panels[k] = Panel(k, xy, ep, [Line(xy[i], xy[j]) for i, j in ep])
    ops = [["seam_equal", ["a", 0], ["b", 0]]]
    p = Pattern("p", panels, [Stitch(("a", 0), ("b", 0))])
    models = {"equal": ops}
    for (a, x), (b, y) in zip(attempts(p, models), proposals(p, models), strict=True):
        assert not a["zero"] and x == y
        assert all(a["approvals"][k] == v for k, v in b["approvals"].items())
    x, y = [0.0, 0.0], [100.0, 0.0]
    p.panels["a"] = Panel("a", [x, y], [(0, 1), (1, 0)], [Line(x, y), Arc(y, x, 60.0)])
    zero = [r for r in attempts(p, models) if r[0]["zero"]]
    assert len(zero) == 2
    for row, lens in zero:
        assert lens is None and not any(row["approvals"].values()) and not row["cut"]


def test_direct_tables():
    scores = {r["method"]: r for r in read("direct_balance_scores")}
    for v in scores.values():
        assert int(v["length_sets"]) == int(v["both_sets"]) + int(v["length_only"])
        assert int(v["request_sets"]) == int(v["both_sets"]) + int(v["request_only"])
    assert scores["emitted"]["both_sets"] == scores["ease_floor"]["both_sets"] == "67"
    assert scores["ease_floor"]["length_sets"] == "86"
    for row in read("direct_balance_pairs"):
        k = {"hit": "length_sets", "correct": "request_sets", "both": "both_sets"}[
            row["criterion"]
        ]
        assert int(row["gain"]) - int(row["loss"]) == int(scores["emitted"][k]) - int(
            scores[row["control"]][k]
        )


def test_edit_tables():
    by = {(x["parent"], x["method"]): x for x in read("program_ease_edit_scores")}
    for v in by.values():
        assert int(v["edits"]) > int(v["zero"]) + int(v["cut"])
        assert int(v["allowed"]) == int(v["miss"]) + int(v["correct_approvals"])
        assert int(v["error"]) == int(v["false"]) + int(v["miss"])
    for x in read("program_ease_edit_extras"):
        p, k = x["parent"], x["method"]
        for key, label in (
            ("extra_allowed", "correct_approvals"),
            ("extra_false", "false"),
        ):
            assert int(x[key]) == int(by[p, k][label]) - int(by[p, k + "_plain"][label])
    assert by["equal", "emitted"]["error_ppm"] == by["equal", "procedure"]["error_ppm"]
