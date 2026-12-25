"""Check single-output effects against each frozen candidate bank."""

import csv
from pathlib import Path


def read(name):
    with (Path(__file__).resolve().parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii"
    ) as f:
        return [
            {
                k: v
                if k
                in (
                    "group",
                    "support",
                    "mode",
                    "bank",
                    "metric",
                    "against",
                    "arm",
                    "control",
                    "policy",
                    "other",
                )
                else int(v)
                for k, v in r.items()
            }
            for r in csv.DictReader(f)
        ]


def totals():
    rows = read("contact_count_scores")
    index = {(r["group"], r["bank"], r["policy"]): r for r in rows}
    assert len(rows) == len(index) == 144
    return index


def test_coverage():
    ref = {(r["group"], r["arm"]): r for r in read("count_vote_scores")}
    scores = totals()
    for (g, b, k), r in scores.items():
        assert (
            r["n"]
            == {
                "all": 500,
                "new": 20,
                "unsupported": 11,
                "unseen": 111,
                "novel": 42,
                "miss": 159,
            }[g]
        )
        assert (
            r["program"]
            <= r["sewn"]
            <= r["graph"]
            <= r["both"]
            <= r["stitches"]
            <= r["n"]
        )
        assert 0 <= r["exact"] <= r["sewn"] and 0 <= r["changed"] <= r["n"]
        if g in ("new", "unsupported"):
            if b == "distinct":
                assert r["stitches"] == r["sewn"]
            if b == "original" or k == "first":
                assert r["sewn"] == 0
        else:
            assert r["sewn"] <= ref[g, b]["available"]
            if k in ("vote", "first"):
                p = ref[g, b if k == "vote" else "first"]
                for m in (
                    "stitches",
                    "both",
                    "graph",
                    "sewn",
                    "exact",
                    "program",
                    "changed",
                ):
                    assert r[m] == p[m]


def test_paired():
    scores = totals()
    pairs = read("contact_count_pairs")
    assert (
        len(pairs)
        == len(
            {
                (
                    v["group"],
                    v["bank"],
                    v["policy"],
                    v["other"],
                    v["control"],
                    v["metric"],
                )
                for v in pairs
            }
        )
        == 120
    )
    for v in pairs:
        g = v["group"]
        a, b = scores[g, v["bank"], v["policy"]], scores[g, v["other"], v["control"]]
        m = v["metric"]
        assert a[m] - b[m] == v["gain"] - v["loss"]
        assert 0 <= v["gain"] <= a[m] and 0 <= v["loss"] <= b[m]
        assert (
            v["delta_ppm"] == round(1e6 * (a[m] - b[m]) / a["n"]) and v["lo"] <= v["hi"]
        )


def test_policy():
    scores = totals()
    (row,) = read("contact_count_gate")
    for key, g, m, margin in (
        ("gain5", "all", "sewn", 5),
        ("program", "all", "program", 0),
        ("unseen", "unseen", "sewn", 0),
    ):
        controls = [scores[g, k, "parts"][m] for k in ("original", "degree")]
        controls.extend(
            scores[g, "distinct", k][m] for k in ("direct", "prior", "rotated", "vote")
        )
        if not margin:
            controls.append(scores[g, "distinct", "first"][m])
        assert row[key] == int(
            scores[g, "distinct", "parts"][m] >= max(controls) + margin
        )
    assert row["unsupported"] == int(
        scores["unsupported", "distinct", "parts"]["sewn"] > 0
    )
    assert (
        row["advance"]
        == row["gain5"] * row["program"] * row["unseen"] * row["unsupported"]
    )
