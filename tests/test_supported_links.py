import pytest
from project_supported_links import trim


def test_removal_keeps_order_relations_direction_and_all_panels():
    lines = [[["a", i], ["b", i], i % 2] for i in range(3)]
    codes = [["gather", 0, 1.2], 0, ["ease", 1, 0.2]]
    g = {
        "meta": {"n_stitches": 3, "n_panels": 3},
        "panels": [1, 2, 3],
        "stitches": lines,
        "relations": codes,
    }
    proposal = [s[:2] for s in lines[::2]]
    result, _ = trim(g, [True, False, True], proposal)
    assert result["panels"] == g["panels"]
    assert result["meta"] == {"n_stitches": 2, "n_panels": 3}
    assert g["meta"]["n_stitches"] == 3
    assert result["relations"] == codes[::2] and result["stitches"] == lines[::2]
    assert len(g["stitches"]) == 3


def test_proposal_must_be_exactly_reproduced():
    g = {"meta": {"n_stitches": 1}, "stitches": [[["a", 1], ["b", 2], 0]]}
    with pytest.raises(ValueError):
        trim(g, [False], [])
    with pytest.raises(ValueError):
        trim(g, [True], [])
    assert "relations" not in trim(g, [True], [[["b", 2], ["a", 1]]])[0]


def test_unmatched_t2_gain_is_not_verification():
    from grade_supported_links import switches

    old = {"t2": 0, "verified": 0, "joint": 0, "complete": 0}
    x = switches(old, dict(old, t2=1))
    assert (
        x["gain_incomplete"] == 1 and not x["gain_complete"] and not x["verified_gain"]
    )
    y = switches(old, dict(old, t2=1, verified=1, joint=0, complete=1))
    assert (
        y["new_match_verified"] == y["verified_gain"] == 1
        and not y["verified_gain_joint"]
    )
    z = switches(dict(old, t2=1), dict(old, t2=1, complete=1, verified=1, joint=1))
    assert z["verified_gain_joint"] and not z["t2_gain"]


def test_equal_paired_endpoints():
    from grade_supported_links import FIELDS, compare

    a = dict.fromkeys(FIELDS, 0)
    b = [(a, a)] * 8
    assert all(
        v["lo_ppm"] == v["hi_ppm"] == v["mean_ppm"] == 0 for v in compare(b, "a", "b")
    )
