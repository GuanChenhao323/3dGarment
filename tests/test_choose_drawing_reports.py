from tests.test_boundary_beam_reports import read


def test_crossed_counts():
    rows = read("choose_drawing")
    z = {(r["subset"], r["execute"], r["selector"]): r for r in rows}
    assert len(z) == len(rows) == 42
    for (sub, execute, s), r in z.items():
        n = int(r["n"])
        assert n == {"all": 500, "unseen": 111, "discord": 30}[sub]
        assert (
            int(r["joint"])
            <= int(r["verified"])
            <= int(r["strict"])
            <= min(int(r["complete"]), int(r["t2"]))
            <= n
        )
        assert (
            r["program"] == z[sub, "mixed", s]["program"]
            and r["panels"] == z[sub, "mixed", s]["panels"]
        )
        if sub == "unseen":
            assert int(r["verified"]) == 0
    for s in ("geometry", "program"):
        assert int(z["all", "mixed", s]["verified"]) == 76
        assert int(z["discord", "mixed", s]["verified"]) == 15
    for r in read("choose_drawing_changes"):
        a = z["all", r["execute"], r["selector"]]
        b = z["all", r["control_execute"], r["control"]]
        f = r["metric"]
        if f.endswith("_ppm"):
            assert abs(int(r["ppm"]) - (int(a[f]) - int(b[f]))) <= 1
        else:
            assert int(a[f]) - int(b[f]) == int(r["up"]) - int(r["down"])
            assert int(r["ppm"]) == 2000 * (int(a[f]) - int(b[f]))
        if r["execute"] == r["control_execute"]:
            assert int(r["up"]) + int(r["down"]) <= int(r["switch"])
