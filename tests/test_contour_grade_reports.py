from tests.test_plan_evidence_tables import read


def test_three_controls_and_fixed_roles():
    scores = read("carc_scores")
    index = {r["method"]: r for r in scores}
    previous = {r["method"]: r for r in read("paired8_lookup_scores")}
    assert len(scores) == len(index) == 7
    for name in ("equal", "procedure", "emitted"):
        old = previous["program_" + name]
        for k, v in index[name].items():
            if k == "method":
                continue
            if k.endswith("_ppm"):
                v = round(v / index[name]["n"])
            assert v == old[k]
    coverage = {(r["source"], r["menu"]): r for r in read("carc_support")}
    for k, v in index.items():
        assert v["n"] == 500 and v["complete"] == 126 and v["generation_rejected"] == 32
        assert v["matched"] == 7632 and v["no_match"] == 11
        assert v["joint"] <= min(v["own"], v["verified"], v["full_rule"])
        assert v["verified"] <= min(v["t2"], v["complete"])
        assert v["correct"] <= v["side"] <= v["kind"] <= v["matched"]
        if "_" in k:
            role, est = k.split("_")
            assert v["full_rule"] == coverage[role, est + "1"]["full"]
            assert v["kind"] == index[role]["kind"] and v["side"] == index[role]["side"]
    contrasts = read("carc_pairs")
    assert (
        len({(r["method"], r["control"], r["metric"]) for r in contrasts})
        == len(contrasts)
        == 54
    )
    for r in contrasts:
        a, b = r["method"], r["control"]
        f = r["metric"]
        diff = index[a][f] - index[b][f]
        assert diff == r["gain"] - r["loss"]
        assert r["gain"] + r["loss"] <= 500
        assert diff * 2000 == r["ppm"] and r["lo"] <= r["ppm"] <= r["hi"]


def test_pair_counts():
    records = read("carc_conflicts")
    assert len(records) == len({(r["method"], r["subset"]) for r in records}) == 14
    coverage = {(r["source"], r["menu"]): r for r in read("carc_support")}
    for r in records:
        tag = r["subset"]
        assert r["pairs"] == {"all": 185, "roles": 41}[tag]
        if tag == "roles":
            assert r["designs"] == 29
        assert r["covered"] <= min(r["designs"], 2 * r["both"])
        assert r["both_joint"] <= min(r["both_verified"], r["both"])
        if "_" in r["method"]:
            role, est = r["method"].split("_")
            allowed = coverage[role, est + "1"]
            assert allowed[tag + "_pairs"] == r["both"]
            assert allowed[tag + "_designs"] == r["covered"]


def test_shared_gains_are_the_same_designs():
    rows = read("carc_overlap")
    assert len(rows) == len({(r["metric"], r["sign"]) for r in rows}) == 10
    effects = {(r["method"], r["control"], r["metric"]): r for r in read("carc_pairs")}
    for r in rows:
        for k in ("frequency", "contour", "original"):
            suffix = "" if k == "original" else "_" + k
            row = effects["emitted" + suffix, "procedure" + suffix, r["metric"]]
            assert row["gain" if r["sign"] == 1 else "loss"] == r[k]
        assert r["frequency"] + r["contour"] == r["common"] + r["union"]
        assert r["keys"] <= r["common"] <= min(r["frequency"], r["contour"])
        assert r["also_original"] <= min(r["common"], r["original"])
        assert r["repeated"] <= r["common"]
        if r["metric"] == "joint" and r["sign"] == 1:
            assert r["common"] == r["also_original"] == r["union"] == 4
