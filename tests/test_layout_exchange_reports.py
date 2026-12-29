import csv

from experiments.structure import exchange_stats as stats
from tests.test_cross_attach_reports import ROOT, read


def data(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {
                k: v if k in ("group", "policy", "contrast", "metric") else int(v)
                for k, v in row.items()
            }
            for row in csv.DictReader(f)
        ]


def test_population_and_treatment_effects():
    old = {
        r["group"]: r
        for r in read("cross_reader_scores")
        if r["layout"] == "height" and r["policy"] == "image"
    }
    arms = {(r["group"], r["policy"]): r for r in data("layout_exchange")}
    assert len(arms) == 20
    for (g, a), r in arms.items():
        assert r["n"] == stats.SIZE[g]
        assert (
            r["valid"]
            + r["generation_rejected"]
            + r["solver_failed"]
            + r["relation_rejected"]
            == 1000000
        )
        assert r["joint"] <= min(r["self_pass"], r["verified"], r["full_rule"])
        if g in ("all", "repeated"):
            assert r["repeated"] == 214 and r["pairs"] == 1034
        if a == "own" and g in old:
            for k in stats.BINARY:
                assert r[k] == round(old[g][k] * 1e6 / r["n"])
            for k in ("iou_ppm", "f1_ppm", "cd_um"):
                assert r[k] == old[g][k]
    pairs = data("layout_exchange_pairs")
    assert len(pairs) == 210
    for row in pairs:
        g, a, k = row["group"], row["contrast"], row["metric"]
        u, v = arms[g, "own"][k], arms[g, a][k]
        d = row["difference"]
        assert abs(d - u + v) <= 1
        assert abs(d - row["positive"] + row["negative"]) <= 1
        if k in stats.BINARY:
            assert row["positive"] <= min(u, 1000000 - v) + 1
            assert row["negative"] <= min(v, 1000000 - u) + 1
        if g == "all":
            assert (
                abs(
                    500 * d
                    - 214 * (arms["repeated", "own"][k] - arms["repeated", a][k])
                )
                <= 500
            )
    limits = data("layout_exchange_intervals")
    assert len(limits) == 56
    for row in limits:
        g, a, k = row["group"], row["contrast"], row["metric"]
        assert g == "repeated" and row["low"] <= row["high"]
        x, y, z, t = (arms[g, m][k] for m in stats.ARMS)
        v = x - y - z + t if a == "interaction" else x - arms[g, a][k]
        assert abs(row["difference"] - v) <= 2
