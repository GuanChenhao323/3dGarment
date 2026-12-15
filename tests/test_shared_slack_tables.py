"""Reconcile every scored arm and paired delta on the original denominator."""

from tests.test_contact_guidance_tables import index


def test_shared_counts_and_deltas():
    base = index("paired8_lookup_scores", "method")
    scores = index("paired8_alternatives_scores", "support", "method")
    pairs = index(
        "paired8_alternatives_pairs", "support", "method", "control", "metric"
    )
    assert len(scores) == 9 and len(pairs) == 54
    for tag, n in (("all", 500), ("complete", 126), ("incomplete", 374)):
        a = scores[tag, "shared"]
        b = scores[tag, "emitted"]
        for k in ("generation_rejected", "complete", "matched", "correct", "full_rule"):
            assert a[k] == b[k]
        for m in ("procedure", "emitted", "shared"):
            r = scores[tag, m]
            assert r["n"] == n
            assert r["joint"] <= min(r["verified"], r["own"], r["full_rule"])
            assert r["verified"] <= r["strict"] <= min(r["t2"], r["complete"])
            assert 0 <= r["repair"] + r["harm"] <= r["matched"]
            if tag == "all":
                for k, v in r.items():
                    if k in ("support", "method"):
                        continue
                    if m != "shared":
                        assert base["program_" + m,][k] == v
                    if not k.endswith("_ppm"):
                        assert (
                            v == scores["complete", m][k] + scores["incomplete", m][k]
                        )
    for (s, m, b, k), r in pairs.items():
        assert m == "shared" and b in ("procedure", "emitted")
        assert r["higher"] + r["lower"] + r["tied"] == r["n"] == scores[s, m]["n"]
        delta = scores[s, m][k] - scores[s, b][k]
        if k.endswith("_ppm"):
            assert abs(delta - r["ppm"]) <= 1
        else:
            assert r["ppm"] == round(1e6 * delta / r["n"])
            if k not in ("repair", "harm"):
                assert delta == r["higher"] - r["lower"]
