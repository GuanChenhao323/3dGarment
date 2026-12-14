"""Reconcile recombined plans with their frozen starting point."""

from tests.test_contact_guidance_tables import index
from tests.test_planned_support_tables import NOVEL


def compare_plans(name, stages):
    fields = ("support", "stage", "arm", "method")
    base = index("parallel_quota_coverage", *fields)
    tab = index(name, *fields)
    assert len(tab) == len(stages) * 4 * 7
    for (tag, s, a, m), r in tab.items():
        assert s in stages
        assert (
            0
            <= r["exact"]
            <= r["collapsed"]
            <= r["oriented"]
            <= r["sewn_order"]
            <= r["incidence"]
            <= r["degrees"]
            <= r["both"]
            <= r["valid"]
            <= r["n"]
        )
        assert (
            sum(
                r[k]
                for k in ("prefix", "unclosed", "short", "empty", "length", "valid")
            )
            == r["n"]
        )
        for ref in ("serial", "balanced"):
            b = base[tag, ref, a, m]
            if ref == s:
                assert all(v == b[k] for k, v in r.items() if k in b)
            for k in ("both", "degrees", "incidence", "exact"):
                w = r[f"{k}_{ref}_gain"]
                l = r[f"{k}_{ref}_loss"]
                assert (
                    r[k] == b[k] + w - l
                    and 0 <= w <= r[k]
                    and 0 <= l <= b[k]
                    and b[k] + w <= r["n"]
                )
        if tag in ("all", "unseen"):
            parts = ("seen", "unseen") if tag == "all" else NOVEL
            for k, v in r.items():
                if isinstance(v, int):
                    assert v == sum(tab[t, s, a, m][k] for t in parts)
    return tab


def test_transitions():
    t = compare_plans("quota_transitions", ("serial", "balanced", "local", "interface"))
    for (_, s, _, _), r in t.items():
        assert (
            r["target_in_train"]
            <= r["target_interface_ok"]
            <= r["target_local_ok"]
            == r["n"]
        )
        assert r["in_train"] <= r["interface_ok"] <= r["local_ok"] <= r["n"]
        if s in ("local", "interface"):
            assert r[s + "_ok"] >= r["valid"]
