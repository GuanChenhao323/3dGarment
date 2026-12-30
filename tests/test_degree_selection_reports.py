from tests.test_plan_evidence_tables import read

MODELS = ("height", "repeat", "address", "incident", "slot", "mean", "count")


def index(name):
    return {(r["group"], r["arm"]): r for r in read(name)}


def test_replay_seven_and_partition():
    scores = index("degree_selection_scores")
    miss = index("degree_selection_missing")
    archives = {**index("panel_tuple_scores"), **index("degree_count_scores")}
    choices = index("degree_selection_choices")
    error = index("degree_selection_errors")
    assert len(error) == len(choices) == 9
    assert len(scores) == len(miss) == 33
    for key, t in scores.items():
        g, k = key
        assert t["n"] == {"all": 500, "unseen": 111, "novel": 42}[g]
        assert miss[key]["n"] == {"all": 118, "unseen": 58, "novel": 30}[g]
        if k in MODELS:
            assert all(archives[key][m] == v for m, v in t.items())
        for a in (scores, miss):
            u = a[g, "union"]
            r = a[key]
            assert all(
                0 <= v <= u[m] <= r["n"]
                for m, v in r.items()
                if m not in ("group", "arm", "failed")
            )
            assert r["failed"] == 0
            assert (
                r["exact"]
                <= r["oriented"]
                <= r["incidence"]
                <= r["both"]
                <= min(r["stitches"], r["panels"])
            )
            assert r["named"] <= r["complete"]
        if key in choices:
            e = error[key]
            n = t["n"]
            assert sum(choices[key][a] for a in MODELS) == n
            assert (
                e["same"] + 2 * (n - e["same"])
                <= e["distinct"]
                <= e["same"] + 7 * (n - e["same"])
            )
            assert e["hit"] == t["incidence"]
            u = scores[g, "union"]
            assert e["no_count"] == n - u["stitches"]
            assert e["no_graph"] == u["stitches"] - u["incidence"]
            assert e["missed"] == u["incidence"] - e["hit"]
            assert miss[g, "union"]["n"] - miss[g, "union"]["stitches"] == e["no_count"]
    pairs = read("degree_selection_pairs")
    assert len(pairs) == 180
    for p in pairs:
        g, k, m = p["group"], p["arm"], p["metric"]
        d = scores[g, k][m] - scores[g, p["control"]][m]
        assert p["higher"] - p["lower"] == d
        if p["control"] == "structure":
            assert p["higher"] + p["lower"] <= error[g, k]["changed"]
        assert p["delta"] == round(1e6 * d / scores[g, k]["n"])
