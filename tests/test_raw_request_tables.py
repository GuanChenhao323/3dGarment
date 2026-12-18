import csv
from pathlib import Path

from raw_request_support import METHODS, REASONS


def read(name, *keys):
    with Path(f"reports/raw_request_{name}.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    data = {
        tuple(r[k] for k in keys): {k: int(v) for k, v in r.items() if k not in keys}
        for r in rows
    }
    assert len(rows) == len(data)
    return data


def check_nested(z):
    for k in ("procedure", "emitted"):
        assert z[k]["hit"] <= z["either"]["hit"]
    for k in ("numbers", "measured_plus", "aligned", "rotated"):
        assert z["either"]["hit"] <= z[k]["hit"]
        if k != "rotated":
            assert z[k]["hit"] <= z["both"]["hit"]
    for k in ("type", "donor"):
        assert z["numbers"][k] == z["either"][k]


def test_design_support():
    z = {k: v for (k,), v in read("designs", "method").items()}
    assert set(z) == set(METHODS)
    check_nested(z)
    for v in z.values():
        assert v["n"] == 500 and v["rejected"] == 32
        assert v["complete"] == 126 == sum(v[m] for m in REASONS)
        for arm in ("either", "rotated"):
            assert v["hit"] - z[arm]["hit"] == v["gain_" + arm] - v["loss_" + arm]
    assert [z[k]["hit"] for k in METHODS[:3]] == [64, 67, 71]


def test_stratum_accounting():
    z = read("seams", "support", "kind", "method")
    for s, n in [("complete", 1854), ("incomplete", 5778)]:
        for k in METHODS:
            all_ = z[s, "all", k]
            assert all_["n"] == n and 0 <= all_["repeat"] <= n
            for col, x in all_.items():
                assert (
                    sum(
                        v[col]
                        for (a, b, c), v in z.items()
                        if a == s and b != "all" and c == k
                    )
                    == x
                )
        for kind in {b for a, b, _ in z if a == s}:
            m = {k: z[s, kind, k] for k in METHODS}
            check_nested(m)
            for v in m.values():
                assert v["n"] == sum(v[a] for a in REASONS)
                assert v["repeat"] == m["either"]["repeat"]
            for k in ("rotated", "aligned"):
                assert m[k]["hit"] - m["either"]["hit"] <= m[k]["repeat"]
