from paper.plot_closure_transfer import read


def unpack(r):
    return {k: int(v) for k, v in r.items() if k not in ("arm", "policy", "group")}


def test_accounting():
    scores = {(r["arm"], r["policy"]): unpack(r) for r in read("partial_scores")}
    continuous = {
        (r["arm"], r["policy"], r["group"]): unpack(r) for r in read("partial_directed")
    }
    assert len(scores) == 8 and len(continuous) == 65
    for (arm, mode, g), x in continuous.items():
        assert x["start"] - x["end"] == x["net"] == x["fixed"] - x["broken"]
        if g != "all":
            continue
        assert x["matched"] + x["missing"] == 14266
        assert x["matched"] + x["unmatched"] == 12452
        for key in (
            "repair",
            "harm",
            "fixed",
            "broken",
            "matched",
            "saved_um",
            "persistent_um",
        ):
            diff = x[key] - sum(
                continuous[arm, mode, j][key]
                for j in ("type", "donor", "amount", "correct")
            )
            assert abs(diff) <= (2 if key.endswith("_um") else 0)
        if (arm, mode) in scores:
            v = scores[arm, mode]
            assert v["raw"] + v["mixed"] + v["projected"] + v["rejected"] == 500
            assert v["repair"] - v["harm"] == x["repair"] - x["harm"] == v["net"]
            assert v["veto"] <= v["raw"]
    for r in read("partial_progress"):
        a, m = r["arm"], r["policy"]
        assert (
            4 * continuous[a, m, "all"]["saved_um"]
            < 3 * continuous[a, "projected", "all"]["saved_um"]
        )
        assert int(r["lost_quarter"]) == 1


def test_advice():
    z = {(r["arm"], r["policy"]): unpack(r) for r in read("advice_scores")}
    assert len(z) == 8
    for a in ("program", "geometry"):
        assert (
            z[a, "cut"]["switched"]
            == z[a, "advice"]["screen"]
            <= z[a, "advice"]["switched"]
        )
    contrasts = read("advice_pairs")
    assert len(contrasts) == 140
    for r in contrasts:
        a, b, m, k = r["arm"], r["base"], r["policy"], r["metric"]
        key, scale = {
            # Total micrometres to millionths of mean millimetres per image.
            "saved": ("saved_um", 1000 // 500),
            "f1": ("f1_ppm", 1),
            "iou": ("iou_ppm", 1),
        }.get(k, (k, 2000))
        rounding = 2 if k == "saved" else int(k in ("iou", "f1"))
        assert (
            abs(int(r["diff_millionths"]) - (z[a, m][key] - z[a, b][key]) * scale)
            <= rounding
        )
        assert int(r["up"]) + int(r["down"]) <= 500


def test_connected_figure():
    from paper.plot_connected_motion import OUT, render

    assert render().encode() == OUT.read_bytes()
    scores = {(r["arm"], r["policy"]): unpack(r) for r in read("connected_scores")}
    for a in ("program", "geometry"):
        x, y = scores[a, "connected"], scores[a, "projected"]
        assert x["fixed"] - x["broken"] == x["directed"]
        assert x["repair"] - x["harm"] == x["net"]
        assert 4 * x["saved_um"] >= 3 * y["saved_um"]
        assert x["cut"] < y["cut"] and x["f1_ppm"] >= y["f1_ppm"]
        assert x["extra"] >= x["mixed"] + x["veto"]
    for r in read("connected_pairs"):
        if r["metric"] in ("verified", "joint", "own"):
            assert int(r["up"]) == int(r["down"]) == 0
