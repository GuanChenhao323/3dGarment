from tests.test_plan_evidence_tables import read


def test_all_fits_reuse_the_same_images_and_checks():
    scores = read("switchmargin_scores")
    indexed = {(r["support"], r["method"]): r for r in scores}
    assert len(indexed) == len(scores) == 18
    for r in scores:
        assert r["n"] == {"all": 500, "unseen": 111, "novel": 42}[r["support"]]
        assert r["n"] >= r["valid"] >= max(r["panels"], r["stitches"])
        assert (
            min(r["panels"], r["stitches"])
            >= r["both"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["exact"]
        )
        assert r["oriented"] >= r["kind"] >= r["donor"] >= r["full"]
        assert r["match"] >= r["three"] >= r["named"]
    for r in read("typed_scores"):
        if r["method"] != "joint":
            copy = indexed[r["support"], "base_" + r["method"]]
            assert all(copy[k] == v for k, v in r.items() if k != "method")
    effects = read("switchmargin_effects")
    assert len(effects) == 120
    for r in effects:
        k = r["metric"]
        a = indexed[r["support"], r["method"]]
        b = indexed[r["support"], r["control"]]
        assert a[k] - b[k] == r["gain"] - r["loss"]
        assert r["gain"] + r["loss"] <= a["n"] == b["n"] == r["n"]
        assert abs((a[k] - b[k]) * 1e6 / r["n"] - r["delta_ppm"]) <= 1
