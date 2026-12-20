"""Reconcile the whole-program results with the paired and selection tables."""

from pathlib import Path

from tests.test_plan_evidence_tables import read


def test_first_proposals():
    rows = read("recurring_counts")
    ref = {(r["support"], r["method"]): r for r in rows}
    assert len(rows) == len(ref) == 12
    for r in rows:
        assert (
            r["n"]
            == r["valid"]
            == r["incidence"] + r["wrong_counts"] + r["wrong_links"]
        )
        assert (
            r["full"]
            <= r["direction"]
            <= r["kind"]
            <= r["oriented"]
            <= r["incidence"]
            <= r["both"]
        )
        assert r["exact"] <= r["oriented"]
        if r["support"] == "novel":
            assert r["outside"] >= r["incidence"]
            assert r["kind"] == 0
    for r in read("recurring_pairs"):
        s, k = r["support"], r["metric"]
        x = ref[s, r["method"]]
        y = ref[s, r["baseline"]]
        assert x[k] - y[k] == r["gain"] - r["loss"]
        assert r["delta_ppm"] == round((x[k] - y[k]) * 1e6 / x["n"])
    for r in read("recurring_reach"):
        s, k = r["support"], r["metric"]
        unique = 0
        for method in ("typed", "directed", "structure", "permuted"):
            n = ref[s, method][k]
            unique += r["only_" + method]
            assert r["all"] + r["only_" + method] <= n <= r["any"] <= r["n"]
        assert r["all"] + unique <= r["any"]
    assert [
        ref["novel", m]["incidence"]
        for m in ("typed", "directed", "structure", "permuted")
    ] == [5, 8, 10, 8]
    assert [
        ref["all", m]["full"] for m in ("typed", "directed", "structure", "permuted")
    ] == [113, 107, 109, 113]
    assert read("recurring_gate") == [{"repeat": 0}]


def test_restricted_dictionary_results():
    limits = {r["method"]: r for r in read("rolelimit_counts")}
    assert len(limits) == 13
    for row in limits.values():
        assert row["unknown"] == 0 and row["signed"] == row["n"] == 42
        assert row["full"] <= row["direction"] <= row["kind"] <= row["signed"]
        assert row["max_nodes"] <= 22
    arms = ("typed", "directed", "structure", "permuted", "shifted", "frequency")
    for m in arms:
        for k in ("signed", "kind", "direction", "full"):
            assert limits[m][k] <= limits[m + "_two"][k] <= limits["all"][k]
    assert [limits[m]["direction"] for m in arms] == [7, 9, 8, 11, 4, 10]
    assert [limits[m + "_two"]["direction"] for m in arms] == [24, 26, 25, 27, 11, 27]
    assert limits["all"]["direction"] == 39 and limits["all"]["full"] == 3
    p = Path(__file__).resolve().parents[1] / "paper" / "additional_experiments.md"
    assert "from nine to 26" in p.read_text(encoding="utf8")
