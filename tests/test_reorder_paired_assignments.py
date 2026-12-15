"""The same reordering applies to each method independently of its success."""

import numpy as np
from assignment_envelope import assignments
from reorder_paired_assignments import ORDERS, maps, summarize


def test_optimal_under_rectangular_reordering():
    rng = np.random.default_rng(13)
    for shape in [(2, 4), (4, 2), (4, 4)]:
        for _ in range(10):
            cost = rng.integers(0, 4, shape)
            original = {tuple(sorted(p)) for p in assignments(cost)}
            values = dict(maps(cost, 103))
            assert tuple(values) == ORDERS and set(values.values()) <= original
            assert values == dict(maps(cost, 103))
    v = dict(maps(np.zeros((2, 2)), 103))
    assert (
        v["original"] == v["reverse_both"] != v["reverse_pred"] == v["reverse_target"]
    )


def test_net_changes():
    rows = [
        {
            tag: dict.fromkeys(
                ("program", "equal", "procedure", "raw"), int(tag == "original")
            )
            for tag in ORDERS
        }
    ]
    totals = summarize(rows)["orders.csv"]
    assert totals[0]["program"] == 1
    for v in totals[1:]:
        assert v["program_loss"] == 1 and v["program_gain"] == v["program"] == 0
