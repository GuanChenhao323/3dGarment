"""Cross-check the aggregate release against the frozen family design and paired comparisons."""

import csv
from pathlib import Path

from draw_external_fronts import FAMILIES, SAMPLE
from grade_external_8b import CONTRASTS, MEASURES, STATUS


def rows(which):
    p = (
        Path(__file__).resolve().parents[1]
        / "reports"
        / ("external_8b_transfer_" + which + ".csv")
    )
    with p.open(newline="") as f:
        return list(csv.DictReader(f))


def test_external_scores():
    all_rows = rows("scores")
    tab = {(r["support"], r["method"]): r for r in all_rows}
    methods = {k for _, k in tab}
    assert len(tab) == len(all_rows) == len(methods) * (1 + len(FAMILIES))
    for k in methods:
        total = tab["all", k]
        for f in (
            *STATUS,
            "complete",
            "panel_count",
            "exact",
            "cut",
            "matched",
            "low_complete",
            "high_complete",
            "overflow",
        ):
            assert int(total[f]) == sum(int(tab[family, k][f]) for family in FAMILIES)
        for family in ("all", *FAMILIES):
            r = tab[family, k]
            n = SAMPLE * (len(FAMILIES) if family == "all" else 1)
            assert sum(int(r[s]) for s in STATUS) == int(r["n"]) == n
            assert int(r["balanced_ppm"]) <= int(r["iou_ppm"]) <= 1000000
            assert int(r["low_ppm"]) <= int(r["f1_ppm"]) <= int(r["high_ppm"])
            assert (
                int(r["low_complete"]) <= int(r["complete"]) <= int(r["high_complete"])
            )
            assert int(r["exact"]) <= int(r["panel_count"]) <= int(r["scored"])
            assert bool(r["cd_um"]) == bool(int(r["scored"]))
    pairs = rows("pairs")
    assert len(pairs) == (len(FAMILIES) + 1) * len(CONTRASTS) * len(MEASURES)
    for r in pairs:
        a, b = r["method"], r["control"]
        assert (a, b) in CONTRASTS and r["metric"] in MEASURES
        n = int(r["n"])
        assert sum(int(r[s]) for s in ("higher", "lower", "tied")) == n
        k = r["metric"]
        diff = int(tab[r["support"], a][k]) - int(tab[r["support"], b][k])
        if k.endswith("_ppm"):
            assert abs(diff - float(r["ppm"])) <= 1
        else:
            assert diff == int(r["higher"]) - int(r["lower"])
        if b.startswith("shift_"):
            assert not any(r[x] for x in ("p_ppm", "lo_ppm", "hi_ppm"))
