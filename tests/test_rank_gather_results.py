import csv
from pathlib import Path


def test_risk_ranks():
    with Path("reports/gather_risk_ranks.csv").open() as f:
        t = {
            r.pop("policy"): {k: int(v) for k, v in r.items()}
            for r in csv.DictReader(f)
        }
    assert len(t) == 13
    for k, r in t.items():
        n = 2477 if k == "all" else 2477 * int(k.split("_")[-1]) // 100
        assert (
            r["selected"]
            == n
            == sum(
                r[j] for j in ("seam_equal", "ease", "gather", "nonmodal", "unmatched")
            )
        )
        assert (
            r["false_low"] - r["benefit_high"]
            <= r["net_low"]
            <= r["net_high"]
            <= r["false_high"] - r["benefit_low"]
        )
    assert t["interval_10"]["net_low"] > 0 > t["geometry_10"]["net_high"]
