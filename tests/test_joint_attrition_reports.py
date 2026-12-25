"""Recover three published studies from disjoint stage and demand counts."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return list(csv.DictReader(f))


FIELDS = [
    "stitches",
    "both",
    "graph",
    "sewn",
    "count",
    "sites",
    "sides",
    "amounts",
    "pass",
]
rows = {
    (r["family"], r["demand"], r["reader"]): {k: int(r[k]) for k in ["n", *FIELDS]}
    for r in read("joint_attrition")
}


def totals(group, arm, demand="all"):
    families = ["contour", "novel"] if group == "unseen" else [group]
    joined = [rows[g, demand, arm] for g in families]
    n = sum(x["n"] for x in joined)
    result = {"n": n}
    for k in FIELDS[:-1]:
        n -= sum(x[k] for x in joined)
        result[k] = n
    result["order"] = result["sewn"]
    return result


def test_partition():
    assert len(rows) == 32
    for (f, g, arm), r in rows.items():
        assert sum(r[k] for k in FIELDS) == r["n"] and min(r.values()) >= 0
        for k, v in r.items():
            if f == "all":
                assert (
                    sum(rows[t, g, arm][k] for t in ("seen", "contour", "novel")) == v
                )
            if g == "all":
                assert (
                    sum(
                        rows[f, t, arm][k]
                        for t in ("none", "equality_only", "separated")
                    )
                    == v
                )
            if k in ("n", "stitches", "both", "graph", "sewn"):
                assert rows[f, g, "ce"][k] == v


def test_cross_check():
    for r in read("count_vote_scores"):
        if r["arm"] == "first" and r["group"] != "miss":
            for a in ("original", "ce"):
                t = totals(r["group"], a)
                for k in ["n", *FIELDS[:4]]:
                    assert t[k] == int(r[k])
    for r in read("gather_separation_counts"):
        if r["group"] != "overlap":
            t = totals("all", "original", r["group"])
            for k in ("n", "order", "sites", "sides", "amounts"):
                assert t[k] == int(r[k])
    for r in read("paired_role_scores"):
        if r["arm"] in ("original", "ce") and r["group"] in (
            "all",
            "novel",
            "unseen",
            "separated",
        ):
            t = (
                totals("all", r["arm"], "separated")
                if r["group"] == "separated"
                else totals(r["group"], r["arm"])
            )
            for k in ("order", "n", "count", "sites", "sides", "amounts"):
                assert t[k] == int(r[k])
    for a in ("original", "ce"):
        for g, n, h in [("all", 338, 28), ("unseen", 95, 0)]:
            hits = [totals(g, a, key) for key in ("equality_only", "separated")]
            assert sum(r["n"] for r in hits) == n
            assert sum(r["amounts"] for r in hits) == h


def test_figure_matches_demand():
    from xml.etree import ElementTree

    path = Path(__file__).resolve().parents[1] / "paper" / "gather_attrition.svg"
    root = ElementTree.parse(path).getroot()
    bars = root.findall(".//{*}rect")[3:]
    labels = [int(t.text) for t in root.findall(".//{*}text") if t.text.isdigit()]
    assert len(bars) == 40 and len(labels) == 20
    i = 0
    for g in ("all", "unseen"):
        for arm in ("original", "ce"):
            hits = [totals(g, arm, key) for key in ("equality_only", "separated")]
            n = sum(t["n"] for t in hits)
            for key in ("order", "count", "sites", "sides", "amounts"):
                expected = sum(t[key] for t in hits)
                assert labels[i] == expected
                assert int(bars[2 * i + 1].get("width")) == round(350 * expected / n)
                i += 1
