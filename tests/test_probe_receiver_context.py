import pytest
from probe_receiver_context import METHODS, VIEWS, measure, summary


def test_oracle_donor_is_distinct_from_role_and_length():
    v = measure(1.5, 150.0, 100.0, 1.5, 95.0, False)
    assert v["within"] == 1 and v["both"] == 0 and v["length_um"] == 5000
    assert measure(1.5, 150.0, 100.0, 2.0, None, True)["error_um"] == 25000
    with pytest.raises(ValueError):
        measure(1.5, 150.0, 100.0, 1.0, 50.0, True)


def test_summary_counts_designs_once_and_pairs_individually():
    v = measure(2.0, 120.0, 60.0, 2.0, 60.0, True)
    item = {"subset": "other", **{k: dict.fromkeys(METHODS, v) for k in VIEWS}}
    rows = summary([{"pairs": [item, item]}, {"pairs": []}])
    assert len(rows) == 16
    assert all(x["both"] == x["gathers"] == 2 and x["designs"] == 1 for x in rows)
