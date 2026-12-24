import csv
from pathlib import Path

from experiments.structure.image_closure import FAMILIES, family_effects


def rows(name):
    with (Path("reports") / f"{name}.csv").open(encoding="ascii") as f:
        return [
            {k: int(x) if x.lstrip("-").isdigit() else x for k, x in row.items()}
            for row in csv.DictReader(f)
        ]


def test_swapping_labels_changes_marginal_intervals():
    blocks = [[[[{0: 0, 1: 1, 2: 2, 3: 3}, {0: 2, 1: 3, 2: 0, 3: 1}]]]]

    def local(m):
        vals = [dict.fromkeys(FAMILIES, (0, 0)) for _ in range(4)]
        vals[0][FAMILIES[int(m[0] == 0)]] = (1, 1)
        vals[2][FAMILIES[int(m[0] != 0)]] = (1, 1)
        return vals

    scores = family_effects(blocks, 2, local)
    for k in FAMILIES[:2]:
        assert scores[k]["over"] == {"low": -1, "high": 1}
    assert scores["gather"]["excluded"] == {"low": 0, "high": 0}


def test_populations_and_contrasts():
    a = {(v["group"], v["arm"]): v for v in rows("image_closure")}
    assert len(a) == 20
    for g, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        assert a[g, "predicted"]["n"] == n
    assert a["all", "predicted"]["eligible"] == 301
    assert a["exact", "predicted"]["eligible"] == 177
    assert a["novel", "predicted"]["eligible"] == 4
    for (g, k), v in a.items():
        assert v["seams"] >= v["over"] >= v["excluded"] >= 0
        assert v["n"] >= v["eligible"] >= v["no_exclusions"]
        if g == "all":
            for field in (
                "eligible",
                "seams",
                "over",
                "excluded",
                "rejected",
                "cut",
                "no_exclusions",
            ):
                assert v[field] == a["exact", k][field] + a["other", k][field]
    fam = rows("image_closure_families")
    pairs = rows("image_closure_pairs")
    assert len(fam) == len(pairs) == 30
    for z in pairs:
        g = z["group"]
        k = z["metric"]
        p = a[g, "predicted"]
        c = a[g, z["control"]]
        assert (
            c["eligible"]
            == p["eligible"]
            == sum(z[j] for j in ("win", "tie", "loss", "sensitive"))
        )
        assert z["low"] <= c[k] - p[k] <= z["high"]
        if z["control"] == "equal":
            tab = [r for r in fam if r["group"] == g and r["metric"] == k]
            assert {r["family"] for r in tab} == set(FAMILIES)
            assert sum(r["seams"] for r in tab) == p["seams"]
            assert (
                sum(r["low"] for r in tab)
                <= z["low"]
                <= z["high"]
                <= sum(r["high"] for r in tab)
            )
