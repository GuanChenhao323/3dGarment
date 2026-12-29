"""Verify composition arithmetic directly against the published aggregate tables."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"
GROUPS = {"all": 500, "unseen": 111, "novel": 42}
ARMS = ("aligned", "static", "marginal", "height")


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {
                k: v
                if k in ("metric", "group", "exposure", "control", "arm")
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def scores():
    rows = read("composition_scores")
    assert len(rows) == 12
    return {(v["group"], v["arm"]): v for v in rows}


def test_archive_and_denominators():
    current = scores()
    for v in read("height_scores"):
        if v["arm"] == "height":
            assert current[v["group"], "height"] == v
    for g, n in GROUPS.items():
        for arm in ARMS:
            v = current[g, arm]
            assert (
                n
                == v["n"]
                == v["failed"] + v["valid"]
                == v["missing"] + v["wrong"] + v["named"]
            )
            assert (
                0
                <= v["exact"]
                <= v["oriented"]
                <= v["incidence"]
                <= v["both"]
                <= min(v["panels"], v["stitches"])
                <= v["valid"]
            )
            assert v["named"] <= v["complete"] <= v["valid"]
            assert v["hits"] <= v["match"] <= min(v["target"], v["pred"])
            if arm == "marginal":
                assert (v["mode_hits"], v["mode_named"]) == (v["hits"], v["named"])


def test_exposure_is_a_partition():
    rows = read("composition_exposure")
    assert len(rows) == 36
    for (g, a), s in scores().items():
        part = [v for v in rows if (v["group"], v["arm"]) == (g, a)]
        assert sorted(x["exposure"] for x in part) == ["absent", "named", "renamed"]
        for key in part[0]:
            if key in ("group", "arm", "exposure"):
                continue
            assert sum(x[key] for x in part) == s[key]
        for r in part:
            assert (
                len(
                    {
                        x["n"]
                        for x in rows
                        if x["group"] == g and x["exposure"] == r["exposure"]
                    }
                )
                == 1
            )


def test_transitions_and_decision():
    t = scores()
    pairs = read("composition_pairs")
    assert len(pairs) == 72
    assert len({(v["group"], v["metric"], v["control"]) for v in pairs}) == 72
    for v in pairs:
        g, m, c = v["group"], v["metric"], v["control"]
        assert 0 < v["groups"] <= GROUPS[g] and v["gain"] + v["loss"] <= GROUPS[g]
        assert v["lo"] <= v["hi"]
        assert t[g, "aligned"][m] - t[g, c][m] == v["gain"] - v["loss"]
        assert v["delta"] == round(1e6 * (v["gain"] - v["loss"]) / GROUPS[g])
    s = t["novel", "aligned"]["oriented"]
    a, h = t["all", "aligned"], t["all", "height"]
    flags = {
        "novel": int(s - t["novel", "height"]["oriented"] >= 3),
        "static": int(s > t["novel", "static"]["oriented"]),
        "orders": int(h["oriented"] - a["oriented"] <= 5),
        "programs": int(h["named"] - a["named"] <= 2),
        "marginal": int(a["named"] >= t["all", "marginal"]["named"]),
    }
    assert read("composition_gate") == [{**flags, "advance": int(all(flags.values()))}]


def test_signed_order_and_joint_witnesses():
    main = scores()
    a = read("composition_order")
    assert len(a) == 15
    table = {(v["group"], v["arm"]): v for v in a}
    for (g, arm), v in table.items():
        assert (
            0
            <= v["full"]
            <= v["direction"]
            <= v["kind"]
            <= v["oriented"]
            <= v["incidence"]
            <= v["both"]
            <= v["n"]
        )
        assert (
            0
            <= v["mode_full"]
            <= v["mode_direction"]
            <= v["mode_kind"]
            <= v["mode_oriented"]
            == v["oriented"]
        )
        assert 0 <= v["named_and_full"] <= min(v["full"], v["named"])
        if arm != "union":
            for j in ("n", "incidence", "oriented", "named", "both"):
                assert v[j] == main[g, arm][j]
            for j in ("kind", "direction", "full", "named_and_full", "mode_full"):
                assert v[j] <= table[g, "union"][j]
        if arm == "marginal":
            assert v["full"] == v["mode_full"]
    pairs = read("composition_order_pairs")
    assert len(pairs) == 36
    for v in pairs:
        g, m, c = v["group"], v["metric"], v["control"]
        a = table[g, "aligned"]
        b = a["mode_" + m] if c == "lookup" else table[g, c][m]
        assert a[m] - b == v["gain"] - v["loss"]
        assert v["delta"] == round(1e6 * (a[m] - b) / a["n"])
        assert v["lo"] <= v["hi"]


def test_training_composition_bounds():
    data = {}
    with (ROOT / "composition_bound.csv").open(encoding="ascii") as f:
        for r in csv.DictReader(f):
            data[r["group"], r["cut"]] = {
                k: int(r[k]) for k in ("n", "graph", "named", "signed", "exact")
            }
    assert len(data) == 12
    for (group, c), values in data.items():
        assert (
            0 <= values["exact"] <= values["signed"] <= values["graph"] <= values["n"]
        )
        assert 0 <= values["named"] <= values["graph"]
        for k, v in values.items():
            assert v <= data[group, "union"][k]
            assert data["all", c][k] == data["exposed", c][k] + data["absent", c][k]
        assert data["all", c]["n"] == 42
    observed = {
        r["exposure"]: r["n"]
        for r in read("composition_exposure")
        if r["group"] == "novel" and r["arm"] == "aligned"
    }
    assert data["absent", "2"]["n"] == observed["absent"]
    assert data["exposed", "2"]["graph"] == observed["named"] + observed["renamed"]
    assert data["exposed", "2"]["named"] >= observed["named"]
