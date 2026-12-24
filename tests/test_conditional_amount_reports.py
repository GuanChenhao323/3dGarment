"""Reconstruct the S213 gate and control coverage from anonymous tables."""

import csv
from pathlib import Path

import pytest


def rows(name):
    path = Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")
    with path.open(encoding="ascii") as f:
        return list(csv.DictReader(f))


def counts(stem="conditional_amount"):
    table = rows(stem + "_counts")
    data = {
        (r["group"], r["arm"]): {
            k: int(v) for k, v in r.items() if k not in ("group", "arm")
        }
        for r in table
    }
    assert len(data) == len(table) == 24
    return data


@pytest.mark.parametrize("stem", ["conditional_amount", "conditional_cells"])
def test_counts(stem):
    data = counts(stem)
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


@pytest.mark.parametrize("stem", ["conditional_amount", "conditional_cells"])
def test_means_and_gate(stem):
    effects = rows(stem + "_errors")
    err = {r["control"]: r for r in effects}
    assert len(err) == len(effects) == 5
    data = counts(stem)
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
    assert rows(stem + "_gate") == [{k: str(v) for k, v in tests.items()}]


@pytest.mark.parametrize("stem", ["conditional_amount", "conditional_cells"])
def test_receiver_diagnostic(stem):
    cases = rows(stem + "_support")
    table = {(r["group"], r["arm"]): r for r in cases}
    assert len(table) == len(cases) == 6
    q = rows(stem + "_errors")[0]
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


def test_nonvisual_estimates_match():
    p = counts()
    c = counts("conditional_cells")
    for (group, arm), d in p.items():
        v = c[group, arm]
        for k, value in d.items():
            if arm not in ("image", "rotated") or k not in (
                "hits",
                "complete",
                "gain",
                "loss",
            ):
                assert value == v[k]
    for stem in ("errors", "support"):
        a, b = [
            rows(k + "_" + stem) for k in ("conditional_amount", "conditional_cells")
        ]
        for x, y in zip(a, b, strict=True):
            if stem == "errors":
                for k in ("n", "seams", "supported", "orders", "control"):
                    assert x[k] == y[k]
                if x["control"] != "rotated":
                    assert x["control_mm"] == y["control_mm"]
            else:
                assert x["n"] == y["n"] and x["full64"] == y["full64"]


def test_envelope():
    z = rows("amount_coverage_bounds")
    table = {
        (r["group"], r["bank"]): {
            k: int(v) for k, v in r.items() if k not in ("group", "bank")
        }
        for r in z
    }
    assert len(z) == len(table) == 8
    p = counts()
    c = counts("conditional_cells")
    for (g, b), r in table.items():
        assert r["n"] == {"all": 500, "separated": 296, "directed": 70, "gain": 13}[g]
        assert (
            r["directed"]
            == {"all": 212, "separated": 70, "directed": 70, "gain": 13}[g]
        )
        assert 0 <= r["source"] <= r["exact"] <= r["interval"] <= r["directed"]
        assert r["below"] + r["above"] <= r["missed"] <= r["requests"]
        if b == "base":
            f = table[g, "full"]
            assert all(f[k] >= r[k] for k in ("source", "exact", "interval"))
            assert all(f[k] <= r[k] for k in ("missed", "below", "above"))
            assert f["requests"] == r["requests"]
        if g in ("all", "separated"):
            for k in ("fixed", "geometry", "lookup", "original"):
                assert r[k] == p[g, k]["complete"]
            if b == "full":
                assert (
                    r["projected"] == p[g, "image"]["complete"]
                    and r["cells"] == c[g, "image"]["complete"]
                )
        if g == "directed":
            assert r["requests"] == 374
            assert all(v == table["separated", b][k] for k, v in r.items() if k != "n")
    sep, gain = table["separated", "full"], table["gain", "full"]
    exact = sep["exact"] >= 10 and gain["exact"] >= 7
    mix = not exact and sep["interval"] >= 10 and gain["interval"] >= 7
    assert rows("amount_coverage_gate") == [
        {
            "select": str(int(exact)),
            "interpolate": str(int(mix)),
            "new": str(int(not exact and not mix)),
        }
    ]
