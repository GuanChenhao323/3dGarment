from tests.test_boundary_beam_reports import read


def test_contour_summary():
    r = read("pose_prior")
    idx = {(v["drawing"], v["subset"], v["method"]): v for v in r}
    assert len(idx) == len(r) == 24
    for (k, s, m), v in idx.items():
        raw = idx[k, s, "raw"]
        assert v["rejected"] == raw["rejected"]
        assert (
            int(v["clean"])
            <= min(int(v["complete"]), int(v["t2"]))
            <= int(v["n"]) - int(v["rejected"])
        )
        assert int(v["neighbors"]) <= int(v["supported"])
        if s == "all":
            assert int(raw["complete"]) == (141 if k == "geometry" else 126)
            assert int(raw["clean"]) == (59 if k == "geometry" else 58)
    for v in read("pose_prior_changes"):
        k, s, f = v["drawing"], v["subset"], v["metric"]
        a = idx[k, s, v["method"]]
        b = idx[k, s, v["control"]]
        assert (
            int(v["repair"]) + int(v["harm"])
            <= int(v["common"])
            <= min(int(a["matched"]), int(b["matched"]))
        )
        assert int(v["up"]) + int(v["down"]) <= int(v["n"])
        if f in ("iou", "f1"):
            if s == "all":
                assert abs(int(v["ppm"]) - (int(a[f]) - int(b[f]))) <= 1
        else:
            assert int(a[f]) - int(b[f]) == int(v["up"]) - int(v["down"])
