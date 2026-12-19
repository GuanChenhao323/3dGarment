from pathlib import Path

import pytest
from check_body_pairs import recount
from plot_assembly_support import figure


def test_pair_switches():
    def z(top):
        return {"opening": {"states": {"239": {"top": top}}}}

    rows = [
        {"arm": "source", "rank": i, "original": z(a), "neutral": z(b)}
        for i, (a, b) in enumerate(((34, 35), (36, 4), (2, 4), (35, 35)))
    ]
    assert recount(rows, "neutral") == {
        "condition": "neutral",
        "n": 4,
        "both_fell": 1,
        "no_longer_fell": 1,
        "new_fall": 1,
        "neither_fell": 1,
    }
    with pytest.raises(ValueError):
        recount(rows + rows[:1], "neutral")


def test_body_plot():
    assert Path("paper/assembly_support.svg").read_text(encoding="utf8") == figure()
