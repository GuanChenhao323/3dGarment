from paper.plot_closure_transfer import read


def test_panel_switch_margins():
    counts = read("panel_switch_counts")
    terms = read("panel_switch_terms")
    assert len(terms) == 28 and len(counts) == 16
    for arm, final, n in (
        ("geometry", "geometry_procedure", 76),
        ("program", "program_emitted", 76),
    ):
        for mode in ("plain", "flip"):
            v = {
                r["term"]: int(r["diff_ppm"])
                for r in terms
                if r["mode"] == mode and r["arm"] == arm
            }
            assert abs(v["panel"] + v["edge"] - v["total"]) <= 1
            assert abs(v["map_first"] + v["shape_last"] - v["total"]) <= 1
            assert abs(v["map_last"] + v["shape_first"] - v["total"]) <= 1
            scores = {
                r["arm"]: int(r["score"])
                for r in read("stitch_f1_loss")
                if r["group"] == "all" and r["mode"] == mode
            }
            assert abs(scores[final] - scores[arm + "_raw"] - v["total"]) <= 1
            d = {
                r["subset"]: r for r in counts if r["mode"] == mode and r["arm"] == arm
            }
            assert int(d["all"]["n"]) == 500 and int(d["verified"]["n"]) == n
            assert int(d["gain"]["n"]) - int(d["loss"]["n"]) == (
                29 if arm == "geometry" else 25
            )
            for row in d.values():
                assert (
                    int(row["up"]) + int(row["down"])
                    == int(row["different"])
                    <= int(row["changed"])
                    <= int(row["n"])
                )
                assert int(row["effect"]) <= int(row["changed"])
