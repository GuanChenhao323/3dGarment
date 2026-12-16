import csv
from pathlib import Path


def test_centroid_public_counts():
    with (Path(__file__).parents[1] / "reports/centroid_probe.csv").open(
        encoding="ascii", newline=""
    ) as stream:
        rows = list(csv.DictReader(stream))
    assert [r["method"] for r in rows] == ["shape", "graph"]
    for row in rows:
        assert row["support"] == "train"
        z = {k: int(v) for k, v in row.items() if k not in ("method", "support")}
        assert z["n"] == 313 and z["panels"] == 109440
        assert (
            0
            <= z["opposing"]
            <= z["discordant"]
            <= z["affected"]
            <= min(z["n"], z["outside"])
        )
        assert 0 <= z["oversized"] <= z["affected"]
        assert z["outside"] <= z["panels"]
        assert 0 <= z["outside_um"] <= z["diagonal_um"]
        assert 0 < z["guarded_um"] <= z["span_um"] + 1
        assert z["peak_um"] >= z["guarded_um"]
