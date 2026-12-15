import math

import pytest
import torch
from anonymous_pattern import decode_rule
from edit_message_amount import STEP, intervene, measure, tables
from train_edge_messages import message


def test_amount_intervention_only_on_both_designated_ports():
    z = torch.zeros(3, 10)
    z[1, 4] = 10
    z[1, 9] = math.log(1.4)
    z[2, 3] = 10
    z[2, 8] = math.log(1.2)
    codes = [decode_rule(s) for s in z.tolist()]
    x = message(z)
    y = intervene(x, 1, codes)
    assert (x != y).nonzero().tolist() == [[1, 5], [4, 5]]
    assert math.exp(float(y[1, 5] - x[1, 5])) == pytest.approx(1.05)
    assert y[4, 5] == y[1, 5]
    with pytest.raises(ValueError, match="Wrong side"):
        intervene(x, 1, [0, ["gather", 0, 1.4], codes[2]])


def test_one_row_keeps_coverage_and_scale():
    v = {
        "response": 0.5,
        "motion_um": 1410,
        "up": 1,
        "down": 0,
        "half": 1,
        "valid_before": 1,
        "hold_pass": 0,
        "new_pass": 1,
        "gain": 1,
        "loss": 0,
        "fresh": 1,
        "recovered": 1,
        "harmed": 0,
        "curve_change": 0,
    }
    rows = [{"tags": ["all"], "status": "ok", "stats": v}] + [
        {"tags": ["all"], "status": k} for k in ("absent", "invalid", "rejected")
    ]
    (r,) = tables(rows)["scores.csv"]
    assert r["n"] == 4
    assert r["ok"] == 1 and r["response_median_ppm"] == 500000


def test_measured_change_distinguishes_repeated_geometry(monkeypatch):
    class Pattern:
        def __init__(self, ratio):
            self.lengths = {"a": 100 * ratio, "b": 100}

        def edge(self, ref):
            t = self.lengths[ref[0]]
            return type("Segment", (), {"length": lambda self: t})()

    monkeypatch.setattr("edit_message_amount.displacement", lambda p, q: 0)
    op = ["gather", ["a", 0], ["b", 0], 1.4]
    changed = [*op[:3], 1.4 * math.exp(STEP)]
    p = Pattern(1.4)
    hold = measure(p, p, [op], 0, changed)
    moved = measure(p, Pattern(1.47), [op], 0, changed)
    assert hold["response"] == hold["gain"] == hold["up"] == 0
    assert moved["response"] == pytest.approx(1)
    assert moved["fresh"] == moved["recovered"] == moved["gain"] == 1


def test_pre_edit_selection_ignores_solver_success():
    from trace_message_edit import select

    rows = [
        {
            "rank": i,
            "status": "stable",
            "fresh": 1,
            "correct": 1,
            "complete": int(i > 113),
            "methods": {"edit": {"hit": int(i == 115)}},
        }
        for i in range(113, 116)
    ]
    assert select(rows)["rank"] == 114
    rows[1]["complete"] = 0
    assert select(rows)["rank"] == 115
    rows[2]["fresh"] = 0
    assert select(rows)["rank"] == 113
    with pytest.raises(ValueError):
        select([{"status": "unmatched"}])


def test_independent_donor_maps_through_reversed_edge_order():
    from types import SimpleNamespace

    from audit_message_edit import classify
    from compare_visible_repairs import pair

    ga, gb = ("front", 0), ("back", 1)
    stitch = SimpleNamespace(a=("p001", 4), b=("p004", 2))
    label = {pair(ga, gb): ("gather", gb, 1.2, 100.0)}
    link = {"source": "gt_match", "gt": [ga, gb]}
    op = ["gather", stitch.b, stitch.a, 1.21]
    assert classify(link, op, label, stitch) == (
        "stable",
        {"correct": 1, "amount": 1.2},
    )
    assert (
        classify(link, ["gather", stitch.a, stitch.b, 1.2], label, stitch)[0]
        == "wrong_side"
    )
    assert classify({"source": "unmatched"}, op, label, stitch)[0] == "unmatched"
    assert (
        classify(link, op, {pair(ga, gb): ("ease", gb, 0.2, 100.0)}, stitch)[0]
        == "wrong_type"
    )
