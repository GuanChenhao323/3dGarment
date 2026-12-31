from experiments.structure.fidelity_survival import GRID, UNIT
from tests.test_degree_forest_tables import records


def test_fidelity_reconciliation():
    rows = records("fidelity_survival")
    idx = {(r["control"], r["criterion"]): r for r in rows}
    assert len(idx) == len(rows) == 18
    ref = {r["method"]: r for r in records("paired8_lookup_scores")}
    ref.update(
        {
            r["method"]: r
            for r in records("paired8_generation_scores")
            if r["method"] == "geometry_raw" and r["support"] == "all"
        }
    )
    grid = records("fidelity_grid")
    g = {(r["control"], r["criterion"], r["iou"], r["f1"]): r for r in grid}
    assert len(g) == len(grid) == 18 * len(GRID) ** 2
    intervals = records("fidelity_intervals")
    stats = {(r["control"], r["criterion"], r["metric"]): r for r in intervals}
    assert len(stats) == len(intervals) == 36
    for (c, m), r in idx.items():
        a = ref["program_emitted"][m]
        b = ref[c][m]
        assert r["positive_area"] + r["negative_area"] + r["tie_area"] == UNIT**2
        assert r["net"] == a - b == r["gain"] - r["loss"]
        assert r["n"] == r["common"] + r["neither"] + r["gain"] + r["loss"] == 500
        assert a == r["common"] + r["gain"]
        assert r["integral_sum"] == r["common_sum"] + r["gain_sum"] + r["loss_sum"]
        assert r["neither_sum"] == 0 and r["gain_sum"] >= 0 >= r["loss_sum"]
        assert stats[c, m, "pass"]["delta_ppm"] == 2000 * r["net"]
        assert (
            abs(stats[c, m, "area"]["delta_ppm"] - r["integral_sum"] / (500 * UNIT))
            <= 0.501
        )
        assert stats[c, m, "area"]["groups"] == 325
        assert g[c, m, 0, 0]["gain"] == r["gain"] and g[c, m, 0, 0]["loss"] == r["loss"]
        for i, x in enumerate(GRID):
            for j, y in enumerate(GRID):
                v = g[c, m, x, y]
                assert (
                    r["min"]
                    <= v["gain"] - v["loss"]
                    == v["emitted"] - v["baseline"]
                    <= r["max"]
                )
                assert v["n"] == 500
                for k in ("emitted", "baseline"):
                    assert (
                        0
                        <= v[k]
                        <= min(
                            g[c, m, x, GRID[max(j - 1, 0)]][k],
                            g[c, m, GRID[max(i - 1, 0)], y][k],
                        )
                    )
