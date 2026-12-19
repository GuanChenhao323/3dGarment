from tests.test_plan_evidence_tables import read


def test_restored_support_and_replacement():
    rows = read("ramount_scores")
    scores = {(x["support"], x["method"]): x for x in rows}
    assert len(scores) == 12
    for original in read("gprotect_switches"):
        t = original["support"]
        if (
            t not in ("all", "complete", "incomplete")
            or original["method"] != "restore"
        ):
            continue
        x = scores[t, "restore"]
        assert (x["n"], x["sites"], x["final"]) == (
            original["true_design"],
            original["true_sites"],
            original["true_after"],
        )
    for (t, m), x in scores.items():
        assert x["n"] == {"all": 35, "complete": 6, "incomplete": 29}[t]
        assert x["sites"] == {"all": 40, "complete": 8, "incomplete": 32}[t]
        if m == "exact":
            assert x["amount"] == x["ideal"] == x["sites"]
            assert x["error_um"] == 0
        for k in ("amount", "ideal", "closed", "final"):
            assert 0 <= x[k] <= x["sites"]
        assert (
            x["joint"]
            <= x["verified"]
            <= min(x["complete"], x["t2"])
            <= x["valid"]
            <= x["n"]
        )
        if t == "all":
            for k, v in x.items():
                if k not in ("method", "support", "error_um"):
                    assert v == scores["complete", m][k] + scores["incomplete", m][k]
    pairs = read("ramount_pairs")
    assert len(pairs) == 96
    for p in pairs:
        a, b = scores[p["support"], p["method"]], scores[p["support"], "restore"]
        key = p["metric"]
        delta = b["other_bad"] - a["other_bad"] if key == "other" else a[key] - b[key]
        assert delta == p["gain"] - p["loss"]
        if key not in ("final", "amount", "other"):
            assert p["changed"] == p["gain"] + p["loss"]
        assert p["changed"] <= a["n"]
