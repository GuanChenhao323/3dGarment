from paper.plot_closure_transfer import read


def test_cut_origin():
    s = {r["stage"]: int(r["fail"]) for r in read("cut_route_stages")}
    d = {r["failed"]: r for r in read("cut_route_causes")}
    assert s["neutral"] >= s["late"] >= 0 and s["neutral"] >= s["wide"]
    assert s["conditioned"] >= s["early"]
    assert s["early"] - int(d["early"]["n"]) == s["wide"] - int(d["wide"]["n"])
    for r in d.values():
        n = int(r["n"])
        assert n == int(r["signatures_new"]) + int(r["shared_only"])
        assert (
            int(r["shared_only"])
            <= int(r["shared_any"])
            <= int(r["other_repaired"])
            <= n
        )
        assert int(r["gain_overlap"]) <= int(r["gain_designs"])
    for row in read("cut_route_types"):
        assert 0 <= int(row["new"]) <= int(row["designs"]) <= int(d[row["failed"]]["n"])


def test_cut_pairing():
    data = {(r["group"], r["arm"]): r for r in read("cut_route_scores")}
    assert len(data) == 21
    for r in read("blind_radius_scores"):
        if r["arm"] not in ("late", "early", "wide"):
            continue
        assert all(data[r["group"], r["arm"]][k] == v for k, v in r.items())
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        a, b = (data[group, k] for k in ("post_early", "post_wide"))
        assert int(a["n"]) == n
        assert a["t1_fail"] == b["t1_fail"]
        for r, key in ((a, "early"), (b, "wide")):
            assert int(r["switch"]) + int(r["t1_fail"]) == int(
                data[group, key]["t1_fail"]
            )
    pairs = read("cut_route_pairs")
    assert len(pairs) == 180
    for r in pairs:
        a, b = [data[r["group"], r[k]] for k in ("a", "b")]
        metric = r["metric"]
        if metric.endswith("_ppm"):
            assert abs(int(a[metric]) - int(b[metric]) - int(r["diff_ppm"])) <= 1
        else:
            assert int(a[metric]) - int(b[metric]) == int(r["higher"]) - int(r["lower"])
    for r in read("cut_route_gate"):
        assert int(r["pass"]) == int(
            int(r["counts_and_fidelity"])
            and int(r["retain"])
            and int(r["lower_ppm"]) > 0
        )
