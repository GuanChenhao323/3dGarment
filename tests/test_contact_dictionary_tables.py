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


def test_all_ceilings_reconcile_to_historical_search():
    q = {(r["group"], r["mode"]): r for r in records("contact_dictionary")}
    m = {r["group"]: r for r in records("contact_fixed_menu")}
    d = {(r["support"], r["mode"]): r for r in records("typed_vocabulary_limit")}
    assert len(q) == 14 and len(m) == 7
    for z in records("dictionary_scale"):
        if z["support"] not in ("all", "unseen", "novel"):
            continue
        t = z["support"], z["mode"]
        assert z["unknown"] == 0 and q[t][z["policy"]] == z["available"]
        assert q[t]["range"] == z["independent"]
        for a, b in zip(
            ("n", "order", "kind", "donor", "median"),
            ("n", "structure", "kind", "side", "full"),
            strict=True,
        ):
            assert q[t][a] == d[t][b]
    for z in records("boundary_menu"):
        if z["group"] not in m or z["arm"] == "independent":
            continue
        k = {"emitted": "joint", "bundle": "bundle"}[z["arm"]]
        for a, b in zip(
            ("order", "kind", "donor", "full"),
            ("signed", "kind", "donor", "full"),
            strict=True,
        ):
            assert m[z["group"]][k + "_" + a] == z[b]
    for (g, mode), r in q.items():
        assert (
            r["n"]
            >= r["order"]
            >= r["kind"]
            >= r["donor"]
            >= r["range"]
            >= r["shared"]
            >= r["bits5"]
            >= r["bits3"]
            >= r["median"]
        )
        if g in ("novel", "all"):
            sub = (
                ("external_new", "self_new", "multiple_new")
                if g == "novel"
                else ("familiar", "novel")
            )
            for j, v in r.items():
                if isinstance(v, int):
                    assert v == sum(q[s, mode][j] for s in sub)
            for j, v in m[g].items():
                if isinstance(v, int):
                    assert v == sum(m[s][j] for s in sub)
