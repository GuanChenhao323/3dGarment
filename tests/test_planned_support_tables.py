"""Validate mutually exclusive novelty strata and paired intervention results."""

from tests.test_completed_tables import rows
from tests.test_contact_guidance_tables import index
from tests.test_planned_stitch_tables import split

NOVEL = {"new_graph": 34, "new_order": 4, "new_gaps": 1, "new_splits": 37}


def partition(tab):
    split(tab)
    for (tag, stage, method), r in tab.items():
        if tag in NOVEL:
            assert r["n"] == NOVEL[tag]
        if tag == "unseen":
            for k, v in r.items():
                if isinstance(v, int):
                    assert v == sum(tab[t, stage, method][k] for t in NOVEL)


def test_coverage():
    frozen = index("planned_stitch_structure", "support", "stage", "method")
    strata = index("planned_stitch_support", "support", "stage", "method")
    assert len(strata) == 63
    partition(strata)
    for key, r in strata.items():
        if key[0] not in NOVEL:
            assert all(v == frozen[key][k] for k, v in r.items())
        assert (
            r["exact"]
            <= r["collapsed"]
            <= r["oriented"]
            <= r["sewn_order"]
            <= r["incidence"]
            <= r["both"]
            <= r["valid"]
            <= r["n"]
        )


def test_revealed():
    frozen = index("planned_stitch_support", "support", "stage", "method")
    exp = index("planned_budget_reveal", "support", "stage", "method")
    assert len(exp) == 42
    partition(exp)
    for (tag, stage, a), r in exp.items():
        if stage == "blind":
            original = frozen[tag, "greedy", a]
            for k, v in r.items():
                if k != "stage":
                    assert v == original[k]
        else:
            assert r["valid"] == r["both"] == r["n"]
        assert (
            r["exact"]
            <= r["collapsed"]
            <= r["oriented"]
            <= r["sewn_order"]
            <= r["incidence"]
            <= r["both"]
        )
    tests = rows("planned_budget_reveal_pairs")
    assert len(tests) == 140
    for p in tests:
        t, a, k = p["support"], p["arm"], p["metric"]
        diff = exp[t, p["method"], a][k] - exp[t, p["control"], a][k]
        assert diff == p["higher"] - p["lower"]
        assert p["higher"] + p["lower"] + p["tied"] == p["n"] == exp[t, "blind", a]["n"]
        assert p["ppm"] == round(diff * 1e6 / p["n"])
