from tests.test_boundary_beam_reports import read


def test_knot_totals_and_controls():
    rows = read("free_knots")
    data = {(r["subset"], r["method"]): r for r in rows}
    assert len(rows) == len(data) == 25
    for v in read("free_run_transfer"):
        if v["method"] not in ("vector", "geometry"):
            continue
        key = "vector" if v["method"] == "vector" else "refit"
        assert data[v["subset"], key] == {**v, "method": key}
    stages = read("free_knot_stages")
    assert len(stages) == 15
    for v in stages:
        assert int(v["changed"]) <= int(v["accepted"]) <= int(v["added"])
        assert int(v["peak_um"]) <= 3000
        if v["subset"] == "all":
            assert (
                sum(int(v[f]) for f in ("accepted", "unsafe", "guard", "merge")) == 96
            )
            assert int(v["merge"]) == 42
        r = data[v["subset"], v["method"]]
        assert (
            int(r["signed_joint"])
            <= int(r["signed_verified"])
            <= int(r["verified"])
            <= int(r["complete"])
        )
    changes = read("free_knot_changes")
    assert len(changes) == 180
    for v in changes:
        a = data[v["subset"], v["method"]]
        b = data[v["subset"], v["control"]]
        f = v["metric"]
        delta = int(a[f]) - int(b[f])
        if f.endswith("_ppm"):
            assert abs(int(v["delta_ppm"]) - delta) <= 1
        else:
            assert int(v["up"]) - int(v["down"]) == delta
