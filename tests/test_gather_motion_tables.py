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


def test_bounds():
    for name in ("gather_assignment", "gather_motion"):
        a, b, c = records(name)
        for k in a.keys() - {"group"}:
            assert a[k] == b[k] + c[k]
        if name == "gather_assignment":
            assert (a["n"], b["n"], c["n"]) == (68, 26, 42)
            for r in (a, b, c):
                assert r["n"] == r["signed"] >= r["panels"] >= r["edges"]
                for k in ("fixed", "free"):
                    assert r["panel_" + k] <= min(r["panels"], r[k])
            assert c["edges"] == 0
        else:
            assert (a["n"], b["n"], c["n"]) == (23, 5, 18)
            for m in ("fixed", "free"):
                assert b[m] == 5 and b[m + "_current"] == 0
                for r in (a, b, c):
                    assert r["n"] - r[m] <= r[m + "_current"]
                    assert (
                        max(
                            r[m + "_" + k] for k in ("frozen", "reference", "candidate")
                        )
                        <= r["n"] - r[m]
                    )
