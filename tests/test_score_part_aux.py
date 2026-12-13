import pytest
from anonymous_pattern import CLOSE, END, FREE, OPEN
from audit_prefix_addresses import shape
from beam_prefix import choices
from score_part_aux import STREAMS, evaluate


def test_arms():
    t = [OPEN, FREE, CLOSE, END]
    item = {}
    for m in STREAMS:
        b = [{"actions": t, "joint": t, "separate": t, "logp": -1.0}]
        item[m] = {"one": [], "beam": b, "picks": choices(b)}
    row = evaluate(item, t, shape(t))
    assert len(row) == 8
    for v in row.values():
        assert (
            v["greedy"]["valid"] == 0 and v["mean"]["exact"] == v["any"]["exact"] == 1
        )
    item["both"]["beam"][0]["joint"] = [OPEN, CLOSE, FREE, END]
    with pytest.raises(ValueError):
        evaluate(item, t, shape(t))
