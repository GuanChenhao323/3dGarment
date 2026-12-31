from tests.test_degree_forest_tables import records


def test_lengths_and_declarations_use_same_cases():
    t = {(r["method"], r["support"]): r for r in records("measured_vote_scores")}
    assert len(t) == 12
    for a, b in (("declared", "procedure"), ("measured", "length")):
        x = t[a, "unsupported"]
        assert all(x[k] == t[b, "unsupported"][k] for k in x if k != "method")
        for k in (a, b):
            u, v, w = (t[k, c] for c in ("all", "supported", "unsupported"))
            assert (u["n"], v["n"], w["n"]) == (500, 216, 284)
            assert u["kind"] >= u["side"] >= u["correct"]
            assert u["joint"] <= min(u["full_rule"], u["verified"])
            for f in u:
                if f not in ("support", "method", "iou_ppm", "f1_ppm"):
                    assert u[f] == v[f] + w[f]
        z = next(
            r
            for r in records("paired8_lookup_scores")
            if r["method"] == "geometry_" + b
        )
        assert all(
            z[f] == v for f, v in t[b, "all"].items() if f in z and f != "method"
        )
    prior = next(
        r
        for r in records("program_vote_scores")
        if r["method"] == "whole" and r["support"] == "all"
    )
    assert all(
        prior[f] == v
        for f, v in t["declared", "all"].items()
        if f in prior and f != "method"
    )


def test_difference_in_differences():
    t = {
        r["method"]: r for r in records("measured_vote_scores") if r["support"] == "all"
    }
    z = {(r["metric"], r["contrast"]): r for r in records("measured_vote_pairs")}
    assert len(z) == 21
    for m in ("verified", "joint", "full_rule", "t2", "strict", "iou_ppm", "f1_ppm"):
        for k, a, b in (
            ("vote", "declared", "measured"),
            ("lookup", "procedure", "length"),
        ):
            d = z[m, k]
            if m.endswith("_ppm"):
                assert abs(d["delta_ppm"] - (t[a][m] - t[b][m])) <= 1
            else:
                assert (
                    d["delta_ppm"]
                    == 2000 * (d["gain"] - d["loss"])
                    == 2000 * (t[a][m] - t[b][m])
                )
        assert (
            abs(
                z[m, "interaction"]["delta_ppm"]
                - z[m, "vote"]["delta_ppm"]
                + z[m, "lookup"]["delta_ppm"]
            )
            <= 1
        )
