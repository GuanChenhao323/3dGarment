"""Check cross-study claims from anonymous tables alone."""

import csv
from pathlib import Path


def rows(name, *keys, **subset):
    with (Path(__file__).parents[1] / "reports" / (name + ".csv")).open(
        encoding="ascii", newline=""
    ) as f:
        raw = [r for r in csv.DictReader(f) if subset.items() <= r.items()]
    result = {
        tuple(r[k] for k in keys): {
            k: int(v) if v.isdigit() else v for k, v in r.items()
        }
        for r in raw
    }
    assert raw and len(raw) == len(result)
    return result


def test_graph_candidates_and_coverage():
    original = rows("repeated_coverage", "metric", pool="union", support="novel")
    coverage = rows("local_recombination", "menu", "stage", support="novel")
    for step in ["both", "incidence", "exact"]:
        hits = [
            coverage[m, step]["feasible"]
            for m in ("emitted", "top_one", "top_two", "vocabulary")
        ]
        assert original[step,]["any"] <= hits[0] and sorted(hits) == hits
    assert all(
        r["n"] == 42 == r["feasible"] + r["infeasible"] and not r["unknown"]
        for r in coverage.values()
    )
    new = (
        coverage["top_two", "incidence"]["feasible"]
        - coverage["top_one", "incidence"]["feasible"]
    )
    forced = rows("required_choices", "support")["added",]
    assert forced["n"] == new == 12
    assert forced["both_needed"] == 11
    blind = rows("second_scores", "support", "method")
    for m in ["restricted", "sum", "bottleneck"]:
        assert blind["all", m]["n"] == blind["all", m]["valid"] == 500
        assert blind["novel", m]["n"] == 42 and blind["novel", m]["incidence"] == 7
        assert (
            blind["added", m]["n"] == new
            and blind["added", m]["both"] == blind["added", m]["incidence"] == 0
        )
    assert all(not r["draw"] for r in rows("second_gates", "method").values())
    data = rows("choice_separation", "family")
    for r in data.values():
        assert r["n"] == r["excluded"] + r["open"] == new
        assert not r["unknown"] and r["minimum_margin_micro"] > 100
        assert 0 <= r["one_rival_sufficient"] <= r["excluded"]
    assert data["whole",]["excluded"] == new and data["split",]["excluded"] == 10


def test_context_bounds_follow_the_same_menu():
    data = rows("incident_groups", "support", "level")
    reach = rows("local_recombination", "menu", "stage", support="novel")
    total = reach["top_two", "incidence"]["feasible"]
    prior = reach["top_one", "incidence"]["feasible"]
    for support, n in [("all", total), ("added", total - prior), ("prior", prior)]:
        g = [data[support, k] for k in ("full", "mask", "presence")]
        for r in g:
            assert r["n"] == n == r["feasible"] + r["unknown"] + r["infeasible"]
            assert r["unknown"] == 0
            assert (
                max(0, r["feasible"] - r["blind_allowed"])
                <= r["possible_rescue"]
                <= min(n - r["blind_allowed"], r["feasible"])
            )
        for k in ("feasible", "blind_allowed"):
            values = [r[k] for r in g]
            assert values == sorted(values)
        for r in g:
            for k in (
                "n",
                "feasible",
                "infeasible",
                "blind_allowed",
                "possible_rescue",
                "unsupported_slots",
            ):
                level = r["level"]
                assert (
                    data["all", level][k]
                    == data["added", level][k] + data["prior", level][k]
                )


def test_paired_vote_tables_include_all_failures():
    baseline = rows("second_scores", "support", method="sum")
    scores = rows("incident_votes", "support", "method")
    for (s, k), r in scores.items():
        assert r["n"] == baseline[s,]["n"] == r["valid"] + r["infeasible"] + r["limit"]
        assert (
            r["incidence"] - scores[s, "filter"]["incidence"] == r["gain"] - r["loss"]
        )
        assert r["valid"] >= r["both"] >= r["incidence"] >= r["oriented"] >= r["exact"]
        if k == "sum":
            for field in (
                "valid",
                "panels",
                "stitches",
                "both",
                "incidence",
                "oriented",
                "exact",
            ):
                assert r[field] == baseline[s,][field]
        if s == "added":
            assert r["both"] == 0
    gates = rows("incident_vote_gates", "method", "control")
    assert len(gates) == 4
    for (m, c), r in gates.items():
        for column, s, k in [
            ("novel", "novel", "incidence"),
            ("oriented", "novel", "oriented"),
            ("exact", "all", "exact"),
        ]:
            assert int(r[column]) == scores[s, m][k] - scores[s, c][k]
        assert (
            r["passed"]
            == int(
                int(r["novel"]) >= 3
                and int(r["oriented"]) > 0
                and int(r["exact"]) >= -5
            )
            == 0
        )
