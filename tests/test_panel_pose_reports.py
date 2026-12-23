from tests.test_boundary_beam_reports import read


def test_pose_counts():
    rows = read("panel_pose")
    data = {(x["drawing"], x["subset"], x["method"]): x for x in rows}
    assert len(data) == len(rows) == 60
    for (k, s, m), r in data.items():
        a = data[k, s, "shape"]
        assert r["n"] == a["n"]
        assert 0 <= int(r["signed"]) <= int(r["feasible"]) <= int(r["n"])
        for f in ("feasible", "signed"):
            assert int(r[f]) - int(a[f]) == int(r[f + "_gain"]) - int(r[f + "_loss"])
    for k, n, c in (("geometry", 34, 31), ("program", 40, 35)):
        r = data[k, "blocked", "pose"]
        assert int(r["feasible"]) == n and int(r["signed"]) == c
        assert int(data[k, "all", "pose"]["signed_loss"]) == 0
    w = read("panel_pose_witness")
    assert len(w) == 2 and sum(int(x["tie"]) for x in w) == 1
    assert sum(int(x["changed"]) for x in w) == 246
