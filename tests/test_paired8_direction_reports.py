from paper.plot_closure_transfer import read


def test_direction_preserves_original_scores():
    raw = {
        r["method"]: r
        for r in read("paired8_generation_scores")
        if r["support"] == "all" and r["method"].endswith("_raw")
    }
    lookup = {r["method"]: r for r in read("paired8_lookup_scores")}
    prior = {
        r["drawing"]: r
        for r in read("interval_matching")
        if r["mode"] == "original" and r["subset"] == "all"
    }
    rows = read("paired8_direction")
    assert len(rows) == len({r["method"] for r in rows}) == 7
    for r in rows:
        k = r["method"]
        assert r["entry_signed"] == prior[k.split("_")[0]]["signed"]
        src = (raw if k.endswith("_raw") else lookup)[k]
        for f in ("verified", "complete", "f1_ppm", "n"):
            assert src[f] == r[f]
        assert r["rejected"] == src["generation_rejected"]
        assert r["joint"] == ("0" if k.endswith("_raw") else src["joint"])
        s = {f: int(v) for f, v in r.items() if f != "method"}
        assert 0 <= s["wrong_flip"] <= s["matched"]
        assert s["flip_f1_ppm"] <= s["f1_ppm"]
        assert s["signed_joint"] <= s["signed_verified"] <= s["verified"]
        assert s["signed_joint"] <= s["joint"] <= s["verified"]
        assert s["entry_signed"] + s["alternative"] <= s["complete"]
        assert all(
            s["signed_verified"]
            <= s["entry_signed"]
            <= s["entry_" + m]
            <= s["complete"]
            for m in ("panel", "cycle", "flip")
        )
        lost = [s["lost_" + m] for m in ("panel", "cycle", "flip")]
        assert max(lost) <= s["verified"] - s["signed_verified"] <= sum(lost)


def test_direction_changes_are_paired():
    totals = {r["method"]: r for r in read("paired8_direction")}
    pairs = read("paired8_direction_pairs")
    assert len(pairs) == 22
    for r in pairs:
        key = r["metric"]
        a, b = totals["program_emitted"], totals[r["control"]]
        delta = int(a[key]) - int(b[key])
        if key.endswith("ppm"):
            assert abs(delta - int(r["diff_ppm"])) <= 1
        else:
            assert delta == int(r["gain"]) - int(r["loss"])
            assert delta * 2000 == int(r["diff_ppm"])
        assert int(r["lo"]) <= int(r["hi"])
