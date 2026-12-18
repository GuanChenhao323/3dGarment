import csv
from pathlib import Path

import pytest
from cluster_strict_sources import (
    CONTRASTS,
    METRICS,
    SELECTORS,
    SOURCES,
    differences,
    tables,
)


def test_direction():
    s = {
        k: {m: {f: int(m == "emitted") for f in METRICS} for m in SOURCES}
        for k in SELECTORS
    }
    assert differences([s]) == [[1] * len(CONTRASTS)]
    with pytest.raises(ValueError, match="cohort"):
        tables([])


def read(k):
    path = (
        Path(__file__).resolve().parents[1]
        / "reports"
        / ("strict_source_" + k + ".csv")
    )
    with path.open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def test_groups_and_margins():
    paired = {
        (r["selector"], r["control"], r["metric"]): int(r["difference"])
        for r in read("pairs")
        if r["source"] == "emitted" and r["selector"] == r["control_selector"]
    }
    joined = read("clusters")
    for g in ("exact", "runs"):
        rows = [r for r in joined if r["grouping"] == g]
        assert [(r["selector"], r["control"], r["metric"]) for r in rows] == CONTRASTS
        for key, z in zip(CONTRASTS, rows, strict=True):
            assert int(z["delta_ppm"]) == 2000 * paired[key]
            assert int(z["leave_min"]) == paired[key] - int(z["max_gain"])
            assert int(z["leave_max"]) == paired[key] - int(z["min_gain"])
            assert int(z["lo_ppm"]) <= int(z["hi_ppm"])
            assert int(z["positive"]) + int(z["negative"]) <= int(z["groups"])
            assert 1 < int(z["groups"]) <= 500
    assert int(joined[-1]["groups"]) <= int(joined[0]["groups"])
