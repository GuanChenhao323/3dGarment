from tests.test_boundary_beam_reports import read


def test_accounting():
    totals = {(r["subset"], r["method"]): r for r in read("free_run_transfer")}
    phases = read("free_run_stages")
    assert len(totals) == 20 and len(phases) == 16
    for r in phases:
        n = int(r["n"])
        assert (
            sum(
                int(r[k])
                for k in ("rejected", "order", "panels", "presence", "same", "proposed")
            )
            == n
        )
        assert sum(
            int(r[k]) for k in ("guard", "metadata", "unsafe", "accepted")
        ) == int(r["requested"])
        assert int(r["changed"]) <= int(r["proposed"]) and int(r["peak_um"]) <= 3000
        v = totals[r["subset"], r["method"]]
        assert int(v["n"]) == n
        for k in ("verified", "joint", "signed_verified", "signed_joint", "t1_fail"):
            assert v[k] == totals[r["subset"], "vector"][k]
    changes = read("free_run_changes")
    assert len(changes) == 216
    for v in changes:
        a = totals[v["subset"], v["method"]]
        b = totals[v["subset"], v["control"]]
        f = v["metric"]
        delta = int(a[f]) - int(b[f])
        if f.endswith("_ppm"):
            assert abs(int(v["delta_ppm"]) - delta) <= 1
        else:
            assert int(v["up"]) - int(v["down"]) == delta
