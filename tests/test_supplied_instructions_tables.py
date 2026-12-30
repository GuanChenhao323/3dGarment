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


def test_supplied_programs():
    table = {(r["group"], r["arm"]): r for r in records("supplied_instructions")}
    assert len(table) == 24
    for r in records("supplied_connectivity"):
        a = table[r["group"], r["arm"] + "_operations"]
        b = table[r["group"], r["arm"] + "_mode"]
        for k, f in [
            ("signed", "oriented"),
            ("kind", "kind"),
            ("donor", "donor"),
            ("median", "full"),
        ]:
            assert a["selected_" + k] == r[f]
        for k in ("signed", "kind", "donor", "legal", "separate", "shared", "median"):
            assert a["available_" + k] == b["available_" + k] >= b["selected_" + k]
            assert a["available_" + k] >= a["selected_" + k]
        for v in (a, b):
            assert v["n"] == r["n"]
            for s in ("selected_", "available_"):
                chain = [
                    v[s + k]
                    for k in (
                        "signed",
                        "kind",
                        "donor",
                        "legal",
                        "separate",
                        "shared",
                        "median",
                    )
                ]
                assert chain == sorted(chain, reverse=True)
                assert chain[0] == r["oriented"]
