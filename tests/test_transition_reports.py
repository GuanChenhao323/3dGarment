from pathlib import Path

import pytest

from experiments.structure.cross_structure_menus import CATEGORIES, classify
from tests.test_plan_evidence_tables import read


def test_partition():
    cases = [
        (0, 0, 0, 0),
        (1, 1, 1, 1),
        (0, 1, 0, 1),
        (0, 0, 1, 1),
        (0, 1, 1, 1),
        (0, 0, 0, 1),
    ]
    assert tuple(classify(*case) for case in cases) == CATEGORIES
    with pytest.raises(ValueError):
        classify(1, 0, 1, 1)


def test_transition_evidence():
    results = {
        (r["support"], r["planner"], r["method"]): r for r in read("transition_counts")
    }
    assert len(results) == 48
    for (s, p, m), r in results.items():
        assert 0 <= r["full"] <= r["direction"] <= r["kind"] <= r["signed"] <= r["n"]
        assert r["bundles"] >= r["changed"] and r["max_width"] == 3 and r["failed"] == 0
        if m in ("joint", "single", "once"):
            for k in ("kind", "direction", "full"):
                assert r[k] <= results[s, p, "bound"][k]
    for r in read("transition_pairs"):
        s, p, k = r["support"], r["planner"], r["metric"]
        assert (
            r["gain"] - r["loss"]
            == results[s, p, "joint"][k] - results[s, p, r["baseline"]][k]
        )
    assert read("transition_gate") == [{"advance": 0}]
    assert [
        results["all", "typed", m]["direction"]
        for m in ("single", "once", "joint", "bound")
    ] == [199, 200, 198, 245]
    path = (
        Path(__file__).resolve().parents[1] / "docs" / "boundary-transitions-results.md"
    )
    table = [
        line.split("|")[2:-1]
        for line in path.read_text(encoding="utf8").splitlines()
        if line.startswith("| ")
    ][1:8]
    for line, m in zip(
        table,
        (
            "single",
            "once",
            "joint",
            "frequency",
            "frequency_joint",
            "shift",
            "shift_joint",
        ),
        strict=True,
    ):
        assert list(map(int, line)) == [
            results["all", p, m][k]
            for p in ("typed", "directed")
            for k in ("kind", "direction", "full")
        ]


def test_crossed_counts():
    rows = {
        (r["support"], r["reader"], r["structure"], r["menu"]): r
        for r in read("structuremenu_counts")
    }
    assert len(rows) == 28
    for r in read("structuremenu_partition"):
        s, p, t, k = r["support"], r["reader"], r["structure_scope"], r["metric"]
        a, b, c, d, e, f = [r[key] for key in CATEGORIES]
        assert rows[s, p, "own", "two"][k] == b
        assert rows[s, p, "own", "all"][k] == b + c + e
        assert rows[s, p, t, "two"][k] == b + d + e
        assert rows[s, p, t, "all"][k] == b + c + d + e + f
        assert rows[s, p, t, "all"]["n"] == a + b + c + d + e + f
    for p in ("typed", "directed"):
        for s in ("all", "unseen", "novel"):
            assert (
                rows[s, p, "four", "all"]["direction"]
                == rows[s, "typed", "four", "all"]["direction"]
            )
            r = next(
                x
                for x in read("transition_counts")
                if x["support"] == s and x["planner"] == p and x["method"] == "bound"
            )
            for k in ("signed", "kind", "direction", "full"):
                assert r[k] == rows[s, p, "own", "two"][k]
        assert [rows["novel", p, s, "all"]["direction"] for s in ("four", "free")] == [
            6,
            39,
        ]
