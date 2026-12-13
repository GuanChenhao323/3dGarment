from tests.test_completed_tables import rows


def test_paired_drape_results():
    data = rows("alteration_drape_closure")
    t = {(r["support"], r["state"], r["arm"]): r for r in data}
    assert len(t) == len(data) == 24
    for (support, state, arm), r in t.items():
        assert (
            r["requests"]
            == {"all": 135, "within": 101, "outside": 34, "supported": 74}[support]
        )
        assert 0 <= r["within1"] <= r["within3"] <= r["requests"] - r["failed"]
        assert r["within3"] == r["closed_with_issue"] + r["closed_without_issue"]
        assert r["whole3"] <= r["within3"]
        if support == "all":
            for metric in (
                "requests",
                "below",
                "inside",
                "crossing",
                "within1",
                "within3",
                "whole3",
                "closed_without_issue",
                "failed",
            ):
                assert r[metric] == sum(
                    t[k, state, arm][metric] for k in ("within", "outside")
                )
    paired = rows("alteration_drape_paired")
    assert len(paired) == 72
    for r in paired:
        c = r["support"], r["state"]
        assert sum(r[k] for k in ("00", "01", "10", "11", "unpaired")) == r["requests"]
        assert r["unpaired"] == 0
        assert r["11"] + r["01"] == t[c[0], c[1], "edit"][r["measure"]]
        assert r["11"] + r["10"] == t[c[0], c[1], "base"][r["measure"]]


def test_unique_vs_repeated():
    data = rows("alteration_drape_parents")
    parents = {(r["support"], r["state"]): r for r in data}
    assert len(parents) == len(data) == 9
    for r in rows("alteration_drape_closure"):
        if r["support"] != "all":
            continue
        p = parents["all", r["state"]]
        assert r["designs"] == p["n"] == 53
        assert p["requests"] == r["requests"] == 135
        k = "weighted_below" if r["arm"] == "base" else "edits_below"
        assert p[k] == r["below"]
        for key in (
            "requests",
            "n",
            "below",
            "inside",
            "crossing",
            "near_body",
            "weighted_below",
            "edits_below",
            "all_below",
            "any_below",
        ):
            assert p[key] == sum(parents[g, r["state"]][key] for g in ("low", "high"))
        assert p["all_below"] <= p["any_below"] <= 53


def test_release_probe():
    data = rows("alteration_support_probe")
    t = {(r["support"], r["state"]): r for r in data}
    assert len(data) == len(t) == 9
    for state in ("original", "held", "released"):
        r = t["all", state]
        assert r["n"] == 4 and t["outside", state]["n"] == t["within", state]["n"] == 2
        for k in ("below", "inside", "crossing", "closed"):
            assert r[k] == t["outside", state][k] + t["within", state][k]
