import pytest

from experiments.structure.draw_novel_counts import FIELDS, make, summarize, tables


def test_no_draw_for_identical_actions():
    x = make(
        None,
        5,
        dict.fromkeys(("first", "totals", "profile"), (1, 0)),
        {"frozen": True},
        False,
    )
    assert list(x["entries"]) == ["first"]
    assert set(x["owners"].values()) == {"first"}


def test_stage_check():
    entry = {"scores": dict.fromkeys(FIELDS, 0), "stage": "complete"}
    with pytest.raises(ValueError, match="Missing"):
        summarize([entry])
    entry["scores"]["complete"] = 1
    assert summarize([entry])["stage_complete"] == 1


def test_repeated_rank():
    with pytest.raises(ValueError, match="population"):
        tables([{"rank": 1}] * 42)
