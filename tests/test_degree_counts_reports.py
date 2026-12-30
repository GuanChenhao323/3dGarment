from tests.test_plan_evidence_tables import read

MODELS = ("slot", "mean", "count")


def test_coverage_and_historical_controls():
    archive = {(r["group"], r["arm"]): r for r in read("panel_tuple_scores")}
    t = {(r["group"], r["arm"]): r for r in read("degree_count_scores")}
    miss = {(r["group"], r["arm"]): r for r in read("degree_count_missing")}
    assert len(t) == 15 and set(miss) == set(t)
    assert len(read("degree_count_pairs")) == 240
    for key, r in t.items():
        g, a = key
        q = miss[key]
        assert r["n"] == {"all": 500, "unseen": 111, "novel": 42}[g]
        assert q["n"] == {"all": 118, "unseen": 58, "novel": 30}[g]
        assert all(q[m] <= r[m] for m in r if m not in ("group", "arm"))
        for row in (q, r):
            assert (
                0
                <= row["exact"]
                <= row["oriented"]
                <= row["incidence"]
                <= row["both"]
                <= min(row["panels"], row["stitches"])
                <= row["n"] - row["failed"]
            )
            assert (
                0
                <= max(row["named"], row["mode_named"])
                <= row["complete"]
                <= row["n"] - row["failed"]
            )
        if a in ("height", "incident"):
            assert q["stitches"] == 0 and all(
                v == archive[key][m] for m, v in r.items()
            )
    for row in read("degree_count_pairs"):
        g, m = row["group"], row["metric"]
        r, b = t[g, row["arm"]], t[g, row["control"]]
        assert row["higher"] - row["lower"] == r[m] - b[m]
        assert row["higher"] + row["lower"] <= r["n"]
        assert row["delta"] == round(1e6 * (r[m] - b[m]) / r["n"])


def test_gate_matches_registration():
    t = {(r["group"], r["arm"]): r for r in read("degree_count_scores")}
    gate = read("degree_count_gate")
    assert set(r["arm"] for r in gate) == set(MODELS)
    h = t["novel", "height"]
    a, b = t["novel", "count"], t["novel", "slot"]
    for r in gate:
        k = r["arm"]
        u = t["novel", k]
        assert r["direct"] == int(
            u["incidence"] >= h["incidence"] + 2
            and u["oriented"] >= h["oriented"]
            and t["all", k]["oriented"] >= t["all", "height"]["oriented"] - 5
            and t["all", k]["failed"] <= t["all", "height"]["failed"]
        )
        assert r["paired"] == int(
            k in ("count", "slot")
            and a["incidence"] >= b["incidence"] + 2
            and a["oriented"] >= b["oriented"]
        )
        assert r["project"] == max(r["direct"], r["paired"])
