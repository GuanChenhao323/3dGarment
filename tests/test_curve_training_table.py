import csv
from pathlib import Path
from xml.etree import ElementTree

from plot_curve_training import render


def test_curve_training_evidence():
    root = Path(__file__).parents[1]
    with (root / "reports/curve_training.csv").open(encoding="ascii", newline="") as f:
        rows = list(csv.DictReader(f))
    for method, peak, epoch, replaced in [
        ("shape", 4434346000, 14, 1379),
        ("graph", 7922124500, 9, 1353),
    ]:
        for center in ("area", "guard"):
            group = [r for r in rows if (r["method"], r["center"]) == (method, center)]
            assert [int(r["epoch"]) for r in group] == list(range(1, 19))
            for r in group:
                assert int(r["panels"]) == 109440
                assert bool(r["replacements"]) == (center == "guard")
                assert (
                    bool(r["active"])
                    == bool(r["mean_excess_um"])
                    == (method == "graph")
                )
                if method == "graph":
                    assert 0 < int(r["mean_excess_um"]) <= int(r["mean_diagonal_um"])
                    assert 0 < int(r["active"]) <= 10000
            if center == "area":
                for field in ("peak_um", "mean_diagonal_um"):
                    assert (
                        int(max(group, key=lambda z: int(z[field]))["epoch"]) == epoch
                    )
                assert int(group[epoch - 1]["peak_um"]) == peak
            else:
                assert max(int(r["peak_um"]) for r in group) < 2620000
                assert max(int(r["mean_diagonal_um"]) for r in group) < 19000
                assert sum(int(r["replacements"]) for r in group) == replaced
    data = (root / "paper/curve_training.svg").read_bytes()
    assert render(rows).encode("ascii") == data
    assert len(ElementTree.fromstring(data).findall(".//{*}polyline")) == 4
