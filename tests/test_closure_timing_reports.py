from paper.plot_closure_transfer import read


def test_closure_timing_stages():
    data = {(r["group"], r["arm"]): r for r in read("closure_timing")}
    assert len(data) == 25
    for r in data.values():
        assert int(r["n"]) == sum(
            int(r[f])
            for f in ("invalid", "endpoint", "direction", "coupled", "feasible")
        )
        for s in ("initial", "solved"):
            assert int(r[s + "_over"]) == sum(
                int(r[s + "_" + f]) for f in ("gather", "seam_equal", "ease")
            )
            assert int(r[s + "_ready"]) <= int(r[s + "_length"]) <= int(r["feasible"])
    for z in read("closure_timing_pairs"):
        a, b = [data[z["group"], z[k]] for k in ("a", "b")]
        for f in ("length", "ready"):
            assert int(a["solved_" + f]) - int(b["solved_" + f]) == int(
                z[f + "_gain"]
            ) - int(z[f + "_loss"])
        if z["paired_seams"] == z["seams"]:
            assert int(b["solved_over"]) - int(a["solved_over"]) == int(
                z["fixed"]
            ) - int(z["broken"])
    baseline = data["eligible", "baseline"]
    assert [int(baseline["solved_" + k]) for k in ("over", "length", "ready")] == [
        554,
        87,
        84,
    ]
