"""Check the permutation distribution and program ceilings without private samples."""

import csv
from fractions import Fraction
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


def test_exact():
    (a,) = read("plan_exchange_gate")
    law = read("plan_exchange_null")
    d = {int(z["hits"]): int(z["ways"]) for z in law}
    assert len(law) == len(d) and min(d.values()) >= 1
    total = sum(d.values())
    assert all(int(r["total"]) == total for r in law)
    obs = int(a["primary"])
    assert obs in d
    p = Fraction(sum(n for k, n in d.items() if k >= obs), total)
    mean = Fraction(sum(n * k for k, n in d.items()), total)
    assert format(float(p), ".12g") == a["tail"]
    assert format(float(mean), ".6f") == a["expected"]
    (z,) = [
        r
        for r in read("plan_exchange_counts")
        if r["group"] == "repeat" and r["metric"] == "sides"
    ]
    assert (z["aligned"], z["expected"]) == (a["primary"], a["expected"])
    gates = {
        "gain5": obs - mean >= 5,
        "positive": int(z["lo"]) > 0,
        "significant": p < Fraction(1, 20),
    }
    assert all(int(a[k]) == v for k, v in gates.items())
    assert int(a["pursue"]) == all(gates.values())
    assert int(a["beats_some"]) == (int(z["above"]) > 0)
    assert int(a["repair5"]) == (int(z["possible"]) - obs >= 5)


def test_nested_and_original():
    base = {
        r["group"]: r for r in read("neural_gather_counts") if r["arm"] == "original"
    }
    rows = read("plan_exchange_counts")
    table = {(r["group"], r["metric"]): r for r in rows}
    assert len(table) == len(rows) == 20
    for g in ("all", "repeat", "separated", "unseen", "novel"):
        seq = [table[g, m] for m in ("count", "sites", "sides", "amounts")]
        for col in ("aligned", "constant", "possible", "expected", "other"):
            vs = [float(r[col]) for r in seq]
            assert vs == sorted(vs, reverse=True)
        for r in seq:
            assert (
                0
                <= int(r["aligned"])
                <= int(r["possible"])
                <= int(r["order"])
                <= int(r["n"])
            )
            assert float(r["expected"]) <= int(r["constant"]) <= int(r["order"])
            assert int(r["above"]) <= int(r["vary"]) <= int(r["streams"])
            assert int(r["lo"]) <= int(r["hi"])
            if g == "repeat":
                assert r["n"] == r["repeated"] == "259" and r["streams"] == "67"
                allrow = table["all", r["metric"]]
                assert allrow["other"] == r["other"]
                assert (
                    abs(
                        float(allrow["expected"])
                        - float(r["expected"])
                        - int(allrow["aligned"])
                        + int(r["aligned"])
                    )
                    < 1e-5
                )
            else:
                assert r["n"] == base[g]["n"] and r["order"] == base[g]["order"]
                assert r["aligned"] == base[g][r["metric"]]


def test_public_figure():
    from experiments.structure.plot_plan_exchange import figure

    assert figure() == (
        Path(__file__).resolve().parents[1] / "paper" / "plan_exchange.svg"
    ).read_text(encoding="utf8")
