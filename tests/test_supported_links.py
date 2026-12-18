import pytest
from project_supported_links import trim


def test_removal_keeps_order_relations_direction_and_all_panels():
    lines = [[["a", i], ["b", i], i % 2] for i in range(3)]
    codes = [["gather", 0, 1.2], 0, ["ease", 1, 0.2]]
    g = {"panels": [1, 2, 3], "stitches": lines, "relations": codes}
    proposal = [s[:2] for s in lines[::2]]
    result, _ = trim(g, [True, False, True], proposal)
    assert result["panels"] == g["panels"]
    assert result["relations"] == codes[::2] and result["stitches"] == lines[::2]
    assert len(g["stitches"]) == 3


def test_proposal_must_be_exactly_reproduced():
    g = {"stitches": [[["a", 1], ["b", 2], 0]]}
    with pytest.raises(ValueError):
        trim(g, [False], [])
    with pytest.raises(ValueError):
        trim(g, [True], [])
    assert "relations" not in trim(g, [True], [[["b", 2], ["a", 1]]])[0]
