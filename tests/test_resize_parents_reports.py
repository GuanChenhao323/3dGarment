from tests.test_boundary_beam_reports import read


def test_parent_tables():
    rows = read("resize_parents")
    z = {(r["subset"], r["parent"], r["mode"]): r for r in rows}
    assert len(z) == len(rows) == 72
    for (s, k, m), r in z.items():
        assert int(r["parents"]) == (
            43
            if s == "common"
            else {"raw": 58, "equal": 59, "emitted": 76, "procedure": 73}[k]
        )
        assert int(r["inputs"]) == 500
        assert int(r["ok"]) - int(z[s, k, "hold"]["ok"]) == int(r["gain"]) - int(
            r["loss"]
        )
        assert (
            int(r["still"])
            <= int(r["ok"])
            <= int(r["attempts"]) - int(r["zero"]) - int(r["cut"])
        )
        if s == "common":
            assert r["attempts"] == z[s, "raw", m]["attempts"]
    for r in read("resize_parents_pairs"):
        s, k = r["subset"], r["parent"]
        assert int(r["common"]) + int(r["gain"]) == int(z[s, k, r["mode"]]["ok"])
        assert int(r["common"]) + int(r["loss"]) == int(z[s, k, r["control"]]["ok"])
    for r in read("resize_parents_reuse"):
        assert sum(int(r[k]) for k in ("earlier", "reused", "fresh")) == int(
            r["parents"]
        )
        assert all(
            0 <= int(r[k]) <= int(r["seams"]) for k in ("equal", "emitted", "lookup")
        )
