import csv
from pathlib import Path


def records(name):
    with (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports", name + ".csv")
        .open(encoding="utf8") as f
    ):
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_training_decomposition():
    folds = records("chord_folds")
    assert {r["fold"] for r in folds} == set(range(5))
    assert tuple(sum(r[k] for r in folds) for k in ("n", "contours", "ports")) == (
        139,
        97,
        7444,
    )
    data = records("chord_influence")
    assert len(data) == 12
    fit = {(r["context"], r["fit"]): r for r in records("chord_fit")}
    for arm in ("teacher", "exposed"):
        for stage in ("raw", "cap"):
            rows = [r for r in data if r["context"] == arm and r["stage"] == stage]
            assert {r["band"] for r in rows} == {"small", "middle", "large"}
            assert all(r["wins"] + r["losses"] == r["ports"] for r in rows)
            assert sum(r["ports"] for r in rows) == 7444
            assert (
                sum(r["delta_mm2"] for r in rows) < 0 < sum(r["delta_um"] for r in rows)
            )
            if stage == "cap":
                mean_change = sum(r["delta_um"] for r in rows) / 7444
                assert (
                    abs(
                        mean_change
                        - fit[arm, arm]["mean_um"]
                        + fit[arm, "original"]["mean_um"]
                    )
                    < 1
                )


def test_holdout_screen():
    t = {r["arm"]: r for r in records("chord_holdout")}
    (g,) = records("chord_screen")
    assert len(t) == 5
    assert all(
        (r["n"], r["ports"]) == (139, 7444) and r["helped"] + r["hurt"] <= 139
        for r in t.values()
    )
    h = t["huber_exposed"]
    for k in ("original", "huber_teacher", "ridge_exposed"):
        assert g[k] == int(
            all(h[m] < t[k][m] for m in ("mean_um", "garment_um", "rms_um"))
        )
    assert g["majority"] == int(h["helped"] > h["hurt"])
    assert g["advance"] == int(all(v for k, v in g.items() if k != "advance")) == 0
