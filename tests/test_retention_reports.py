from paper.plot_closure_transfer import read


def test_retention_baselines():
    rows = read("retention_scores")
    assert len(rows) == 10
    table = {(r["arm"], r["policy"]): r for r in rows}
    direct = {r["method"]: r for r in read("paired8_direction")}
    orig = {
        r["method"]: r
        for r in read("paired8_generation_scores")
        if r["support"] == "all"
    }
    lookup = {r["method"]: r for r in read("paired8_lookup_scores")}
    for arm, key, changed, lost in [
        ("geometry", "geometry_procedure", 129, 60),
        ("program", "program_emitted", 133, 67),
    ]:
        for mode, name, src in [
            ("projected", key, lookup),
            ("raw", arm + "_raw", orig),
        ]:
            r = table[arm, mode]
            for f in ["n", "rejected", "f1_ppm", "flip_f1_ppm", "verified"]:
                assert r[f] == direct[name][f]
            assert r["t2"] == src[name]["t2"] and r["cut"] == src[name]["t1_fail"]
            assert abs(int(r["iou_ppm"]) - int(src[name]["iou_ppm"])) <= 1
            if mode == "projected":
                assert r["joint"] == src[name]["joint"] and r["own"] == src[name]["own"]
        for mode in ("assignment", "nearest", "own"):
            r = table[arm, mode]
            assert int(r["missed"]) + int(r["avoided"]) == int(r["changed"]) == changed
            assert int(r["rescued"]) <= int(r["losses"]) == lost
            assert (
                int(r["rescued"])
                <= int(r["avoided"])
                <= int(r["restored"])
                <= 500 - int(r["rejected"])
            )


def test_retention_pairs():
    table = {(r["arm"], r["policy"]): r for r in read("retention_scores")}
    pairs = read("retention_pairs")
    assert len(pairs) == 64
    for r in pairs:
        metric = r["metric"]
        a, b = table[r["arm"], r["policy"]], table[r["arm"], "projected"]
        delta = int(a[metric]) - int(b[metric])
        if metric.endswith("_ppm"):
            assert abs(delta - int(r["diff_ppm"])) <= 1
        else:
            assert delta == int(r["up"]) - int(r["down"])
            assert delta * 2000 == int(r["diff_ppm"])
