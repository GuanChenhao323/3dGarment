"""Cross-check public summaries of the controlled alteration follow-up."""

from tests.test_completed_tables import rows


def relaxed():
    tab = rows("alteration_relaxed")
    ix = {(r["support"], r["arm"]): r for r in tab}
    assert len(ix) == len(tab) == 90
    return ix


def test_linkage_partition():
    ix = relaxed()
    for r in rows("alterations"):
        if r["support"] != "all":
            continue
        m = r["arm"]
        old = ix["initial", m]
        full = ix["all", m]
        recovered = ix["additional", m]
        assert full["requests"] == r["requests"] == 3852
        assert recovered["ok"] == recovered["requests"] == 1000
        for k in ("ok", "feasible", "retained", "unsafe", "missed"):
            assert r[k] == old[k]
            assert (
                r[k] + recovered[k] == full[k] == ix["exact", m][k] + ix["local", m][k]
            )


def test_support_grid():
    ix = relaxed()
    data = rows("alteration_support")
    assert (
        len({(r["minimum"], r["percent"], r["support"]) for r in data})
        == len(data)
        == 64
    )
    for r in data:
        assert r["program"] == r["both"] + r["program_only"]
        assert r["geometry"] == r["both"] + r["geometry_only"]
        assert r["added"] == r["program"] - r["original"]
        assert r["added_streams"] <= r["added_designs"] <= r["added"]
        if (r["minimum"], r["percent"]) == (5, 90):
            k = "retained" if r["support"] == "feasible" else "unsafe"
            for m in ("program", "geometry"):
                assert r[m] == ix["all", "support_" + m][k]
            assert not r["outside_mode"]
            assert not r["added_local"]


def test_boundary_exports():
    ix = relaxed()
    data = rows("alteration_exports")
    assert len(data) == 18
    for r in data:
        support = r["support"]
        k = "retained" if r["feasible"] else "unsafe"
        assert r["requests"] == ix[support, "program"][k] - ix[support, "original"][k]
        assert r["clean"] + r["over"] + r["failures"] <= r["requests"]
        assert r["issues"] + r["failures"] <= r["requests"]
