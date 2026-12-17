import pytest
from grade_caption_topology import METHODS, gate, source_tag


def test_description_limits():
    assert source_tag(112, False) == "unqueried"
    assert source_tag(113, False) == "missing"
    assert source_tag(113, True) == "available"
    with pytest.raises(ValueError, match="cache"):
        source_tag(112, True)


def test_decisions():
    x = {
        (t, k): dict.fromkeys(("incidence", "oriented", "exact"), 0)
        for t in ("all", "novel", "outside")
        for k in METHODS
    }
    assert gate(x)["draw"] == gate(x)["coverage"] == 0
    x["all", "caption"]["incidence"] = 1
    assert gate(x)["draw"]
    x["all", "shift"]["incidence"] = 1
    assert not gate(x)["draw"]
    x["novel", "caption"]["incidence"] = 3
    x["outside", "caption"]["incidence"] = 2
    assert gate(x)["coverage"]
    x["novel", "shuffled"]["incidence"] = 3
    assert not gate(x)["coverage"]
    x["all", "shift"]["incidence"] = 0
    x["all", "joint"]["exact"] = 1
    assert not gate(x)["draw"]


def test_candidate_labels_do_not_change_description_support():
    from grade_caption_topology import description_tags

    assert description_tags(["missing", "all", "novel"], "available") == [
        "all",
        "novel",
        "available",
    ]
    assert description_tags(["missing", "all"], "missing") == ["all", "missing"]
