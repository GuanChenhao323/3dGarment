import given_graph_radius as g
import pytest


def test_inclusion_and_unreachable():
    assert g.flags(11, 10)["free_only"] == 1
    assert g.flags(None, None)["infeasible"] == 1
    assert g.flags(None, 40)["within_50"] == 1
    with pytest.raises(ValueError):
        g.flags(5, 6)
    with pytest.raises(ValueError):
        g.flags(10, None)


def test_rejected():
    v = dict.fromkeys(g.FIELDS, 0)
    v["generation_rejected"] = 1
    z = g.summary([{"rank": 1, "unseen": 1, "joint": v, "plain": v}])
    assert len(z) == 4 and all(
        x["generation_rejected"] == x["n"] == 1 and x["vertex_um"] == "" for x in z
    )


def test_forbid_changed_partners():
    with pytest.raises(ValueError):
        g.assess({"stitches": []}, {"stitches": [1]}, [])
