from paper.plot_closure_transfer import read


def test_accounting_totals_and_original_endpoints():
    data = read("stitch_f1_loss")
    before = {r["method"]: r for r in read("paired8_direction")}
    assert len(data) == 16
    index = {(r["group"], r["mode"], r["arm"]): r for r in data}
    assert len(index) == 16
    for (group, mode, arm), r in index.items():
        assert int(r["n"]) == (500 if group == "all" else 452)
        for key in [
            "rejection",
            "count",
            "degrees",
            "panels",
            "pairs",
            "edges",
            "score",
        ]:
            assert 0 <= int(r[key]) <= 1000000
        assert (
            abs(
                sum(
                    int(r[k])
                    for k in ("rejection", "count", "degrees", "panels", "pairs")
                )
                - int(r["through_pairs"])
            )
            <= 3
        )
        assert (
            abs(int(r["through_pairs"]) + int(r["edges"]) + int(r["score"]) - 1000000)
            <= 1
        )
        raw = index[group, mode, arm.split("_")[0] + "_raw"]
        assert all(raw[k] == r[k] for k in ("rejection", "count", "degrees"))
        if group == "all":
            assert int(r["rejection"]) == 2000 * int(before[arm]["rejected"])
            f = "flip_f1_ppm" if mode == "flip" else "f1_ppm"
            assert abs(int(r["score"]) - int(before[arm][f])) <= 1
        else:
            assert r["rejection"] == "0"


def test_signed_change_and_path():
    terms = read("stitch_f1_terms")
    lookup = {
        (r["group"], r["mode"], r["method"], r["control"], r["term"]): int(
            r["diff_ppm"]
        )
        for r in terms
    }
    assert len(terms) == len(lookup) == 128
    for (g, m, a, b, k), value in lookup.items():
        if k == "score":
            assert (
                abs(
                    value
                    - lookup[g, m, a, b, "through_pairs"]
                    - lookup[g, m, a, b, "edges"]
                )
                <= 1
            )
        if (a, b) == ("program_emitted", "geometry_raw"):
            assert (
                abs(
                    value
                    - lookup[g, m, "program_raw", b, k]
                    - lookup[g, m, a, "program_raw", k]
                )
                <= 1
            )
        if (a, b) == ("program_emitted", "program_raw") and k in (
            "rejection",
            "count",
            "degrees",
        ):
            assert value == 0
