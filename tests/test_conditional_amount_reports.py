"""Reconstruct the S213 gate and control coverage from anonymous tables."""

import csv
from pathlib import Path


def rows(name):
    path = Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")
    with path.open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def counts():
    table = rows("conditional_amount_counts")
    data = {
        (r["group"], r["arm"]): {
            k: int(v) for k, v in r.items() if k not in ("group", "arm")
        }
        for r in table
    }
    assert len(data) == len(table) == 24
    return data


def test_counts():
    data = counts()
    prev = {r["group"]: r for r in rows("gather_separation_counts")}
    for (g, k), v in data.items():
        n, e, d = {
            "all": (500, 301, 212),
            "separated": (296, 143, 70),
            "unseen": (111, 29, 7),
            "novel": (42, 4, 0),
        }[g]
        assert (v["n"], v["order"], v["directed"]) == (n, e, d)
        ctrl = data[g, "original"]
        for f in ("target", "matched", "requests", "usable", "supported"):
            assert v[f] == ctrl[f]
        assert 0 <= v["hits"] <= v["matched"] <= min(v["target"], v["requests"])
        assert 0 <= v["usable"] <= v["matched"]
        assert v["usable"] <= v["supported"] <= v["requests"]
        assert v["matched"] - v["usable"] <= v["requests"] - v["supported"]
        assert 0 <= v["gain"] <= v["complete"] <= d
        assert 0 <= v["loss"] <= ctrl["complete"]
        assert v["complete"] + v["loss"] <= d
        assert v["complete"] - ctrl["complete"] == v["gain"] - v["loss"]
        if g in ("all", "separated"):
            assert ctrl["complete"] == int(prev[g]["amounts"])


def test_means_and_gate():
    effects = rows("conditional_amount_errors")
    err = {r["control"]: r for r in effects}
    assert len(err) == len(effects) == 5
    data = counts()
    assert len({r["image_mm"] for r in effects}) == 1
    for r in effects:
        assert int(r["n"]) == 70 and 1 < int(r["orders"]) <= 70
        assert 0 <= int(r["supported"]) <= int(r["seams"])
        assert int(r["better"]) + int(r["worse"]) <= 70
        delta = float(r["image_mm"]) - float(r["control_mm"])
        assert abs(1e6 * delta - int(r["delta_nm"])) < 0.52
        for s in ("", "cluster_"):
            assert int(r[s + "lo_nm"]) <= int(r[s + "hi_nm"])
    tests = {
        k: int(max(int(err[k]["delta_nm"]), int(err[k]["cluster_hi_nm"])) < 0)
        for k in ("geometry", "rotated")
    }
    tests["separated"] = int(
        all(
            data["separated", "image"]["complete"] > data["separated", m]["complete"]
            for m in err
        )
    )
    tests["all"] = int(
        data["all", "image"]["complete"] >= data["all", "original"]["complete"]
    )
    tests["signal"] = tests["geometry"] * tests["rotated"]
    tests["execute"] = int(all(tests.values()))
    assert rows("conditional_amount_gate") == [{k: str(v) for k, v in tests.items()}]


def test_receiver_diagnostic():
    cases = rows("conditional_amount_support")
    table = {(r["group"], r["arm"]): r for r in cases}
    assert len(table) == len(cases) == 6
    q = rows("conditional_amount_errors")[0]
    for arm in ("image", "rotated"):
        all_rows, ok, missing = [
            table[k, arm] for k in ("all", "supported", "fallback")
        ]
        assert all_rows["n"] == q["seams"] and ok["n"] == q["supported"]
        assert int(ok["full64"]) <= int(ok["n"])
        assert all_rows["full64"] == ok["full64"]
        assert int(all_rows["n"]) == int(ok["n"]) + int(missing["n"])
        for k in (
            "move_sum_mm",
            "error_delta_sum_mm",
            "better",
            "worse",
            "gained",
            "lost",
        ):
            assert float(missing[k]) == 0 and all_rows[k] == ok[k]
        assert abs(float(ok["error_delta_sum_mm"])) <= float(ok["move_sum_mm"]) + 1e-7
        assert int(ok["better"]) + int(ok["worse"]) <= int(ok["n"])
        assert int(ok["better"]) >= int(ok["gained"]) and int(ok["worse"]) >= int(
            ok["lost"]
        )
