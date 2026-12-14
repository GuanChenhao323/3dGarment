"""All image denominators and comparisons for optional slot generation."""

from tests.test_quota_transition_tables import compare_plans


def test_optional_plans():
    stages = ("serial", "balanced", "ordinal_raw", "ordinal", "aligned_raw", "aligned")
    t = compare_plans("aligned_quotas", stages)
    for (tag, s, a, m), r in t.items():
        ref = t[tag, "ordinal", a, m]
        for k in ("both", "degrees", "incidence", "exact"):
            w = r[f"{k}_ordinal_gain"]
            l = r[f"{k}_ordinal_loss"]
            assert (
                r[k] == ref[k] + w - l
                and 0 <= w <= r[k]
                and 0 <= l <= ref[k]
                and ref[k] + w <= r["n"]
            )
        for key in ("ordinal", "aligned"):
            assert (
                0
                <= r[key + "_raw_plan"]
                <= r[key + "_plan"]
                <= r[key + "_support"]
                <= r["n"]
            )
            assert r[key + "_plan"] <= t[tag, key, a, m]["degrees"]
            assert r[key + "_raw_plan"] <= t[tag, key + "_raw", a, m]["degrees"]
            for suffix in ("_plan", "_raw_plan", "_support"):
                assert (
                    r[key + suffix]
                    == t[tag, "serial", "geometry", "joint"][key + suffix]
                )
        if s in ("ordinal", "aligned"):
            assert r["prefix"] == r["unclosed"] == r["short"] == 0


def test_independent_check():
    from tests.test_contact_guidance_tables import index

    tab = index("aligned_quotas", "support", "stage", "arm", "method")
    check = index("slot_incidence", "support", "arm", "method")
    assert len(check) == 4
    for (tag, arm, method), r in check.items():
        assert tag == "new_graph"
        prior = tab[tag, "aligned", arm, method]
        for k in (
            "n",
            "degrees",
            "incidence",
            "sewn_order",
            "oriented",
            "collapsed",
            "exact",
        ):
            assert r[k] == prior[k]
        assert r["fewer_free"] <= r["collapsed"] - r["exact"]
        assert r["same_size"] + r["fewer_free"] <= r["incidence"]
