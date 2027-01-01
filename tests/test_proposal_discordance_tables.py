from collections import Counter

from tests.test_degree_forest_tables import records


def test_selected_endpoints():
    t = records("proposal_discordance")
    groups = records("proposal_group_checks")
    assert len(groups) == 8
    for x in groups:
        counts = Counter()
        for r in t:
            if r["control"] != x["control"]:
                continue
            a, b = r["predicted"], r["comparison"]
            for k, v in (("pred", a), ("control", b)):
                assert v.startswith("v1") == (r["why_" + k] == "pass")
                assert ("f1" in v) == (r["errors_" + k] == 0)
            if x["metric"] == "verified":
                counts[int(a[1]) - int(b[1])] += r["n"]
            else:
                counts[int(a == "v1_f1_s1") - int(b == "v1_f1_s1")] += r["n"]
        assert x["up"] == counts[1] and x["down"] == counts[-1]
        assert x["leave_min"] == counts[1] - counts[-1] - x["max_gain"]
        assert x["leave_max"] == counts[1] - counts[-1] - x["min_gain"]


def test_geometry_and_command_changes():
    rows = [r for r in records("proposal_discordance") if r["control"] == "lookup"]
    gains = [r for r in rows if r["predicted"] == "v1_f1_s1"]
    assert sum(r["n"] for r in gains) == 8
    assert sum(r["n"] for r in gains if r["why_control"] == "pass") == 5
    assert sum(r["n"] for r in gains if r["auto_pred"] != r["auto_control"]) == 1
    loss = Counter()
    for r in rows:
        if r["why_control"] == "pass" and r["why_pred"] != "pass":
            assert r["comparison"] == "v1_f0_s1" and r["errors_control"] >= 2
            loss[r["why_pred"]] += r["n"]
    assert loss == {"residual": 4, "t2": 2, "incomplete": 1}
