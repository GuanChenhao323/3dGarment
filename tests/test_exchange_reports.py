"""Reconcile generation, exposure and paired changes with earlier Typed results."""

from tests.test_plan_evidence_tables import read


def test_exchange_partition():
    results = {(r["support"], r["method"]): r for r in read("exchanged_counts")}
    assert len(results) == 12
    for (tag, arm), r in results.items():
        assert (
            0
            <= r["full"]
            <= r["direction"]
            <= r["kind"]
            <= r["oriented"]
            <= r["incidence"]
            <= r["both"]
            <= r["valid"]
            <= r["n"]
        )
        assert r["exact"] <= r["oriented"]
        assert r["incidence"] + r["wrong_links"] + r["wrong_counts"] == r["valid"]
        assert 0 <= r["exposed_hits"] <= r["anon_hits"] <= r["incidence"]
        assert r["exposed_hits"] <= r["exposed"] <= r["anon_exposed"] <= r["n"]
        assert r["anon_hits"] <= r["anon_exposed"]
        assert r["anon_exposed"] == results[tag, "typed"]["anon_exposed"]
        if arm == "typed":
            old = next(
                row
                for row in read("recurring_counts")
                if row["method"] == arm and row["support"] == tag
            )
            assert all(r[k] == v for k, v in old.items())
    for r in read("exchanged_pairs"):
        a = results[r["support"], r["method"]]
        b = results[r["support"], r["baseline"]]
        assert a[r["metric"]] - b[r["metric"]] == r["gain"] - r["loss"]
        assert r["delta_ppm"] == round(1e6 * (r["gain"] - r["loss"]) / a["n"])
    for r in read("exchanged_reach"):
        for m in ("typed", "transport", "static", "permuted"):
            assert (
                r["all"] + r["only_" + m]
                <= results[r["support"], m][r["metric"]]
                <= r["any"]
                <= r["n"]
            )
    t = results["novel", "transport"]
    b = results["novel", "typed"]
    x = results["all", "transport"]
    y = results["all", "typed"]
    repeat = (
        t["incidence"] >= b["incidence"] + 4
        and t["oriented"] >= b["oriented"] + 3
        and min(
            t["incidence"] - results["novel", m]["incidence"]
            for m in ("static", "permuted")
        )
        > 0
        and x["incidence"] >= y["incidence"] - 5
        and x["full"] >= y["full"] - 2
    )
    assert read("exchanged_gate") == [{"repeat": int(repeat)}]


def test_no_graph_gain_beyond_exchange_catalog():
    results = {(r["support"], r["method"]): r for r in read("exchanged_counts")}
    for m, expected in zip(
        ("typed", "transport", "static", "permuted"),
        ((303, 2, 3), (322, 2, 1), (314, 1, 4), (317, 2, 4)),
        strict=True,
    ):
        a = results["all", m]
        b = results["novel", m]
        assert (b["exposed"], b["anon_exposed"]) == (4, 5)
        assert (
            a["incidence"] - b["incidence"],
            b["anon_hits"],
            b["incidence"] - b["anon_hits"],
        ) == expected
    assert read("exchanged_gate") == [{"repeat": 0}]


def test_edit_signs_and_chart():
    from experiments.structure.plot_exchange_results import ROOT, figure

    assert (ROOT / "paper" / "exchange_results.svg").read_text(
        encoding="utf8"
    ) == figure()
    rows = read("editdelta_scores")
    assert len(rows) == 54
    for r in rows:
        assert r["eligible"] <= r["n"] and r["eligible"] <= r["pairs"] - r["zeros"]
    q = {
        r["arm"]: r
        for r in rows
        if r["support"] == "novel" and r["policy"] == "counts" and not r["single"]
    }
    t = q["transport"]
    assert t["eligible"] == 17 and t["pairs"] == 19 and t["positive_ppm"] == 1000000
    assert (
        t["mse_ppm"] < 1000000 < min(q[m]["mse_ppm"] for m in ("permuted", "shifted"))
    )
    assert read("editdelta_gate") == [{"reuse": 1}]


def test_report_lines():
    from experiments.structure.plot_exchange_results import ROOT

    rows = read("exchanged_counts")
    doc = (ROOT / "docs" / "exchanged-training-results.md").read_text(encoding="utf8")
    lines = [r for r in doc.splitlines() if r.startswith("| ")][1:13]
    for r, line in zip(rows, lines, strict=True):
        assert list(map(int, line.split("|")[3:-1])) == [
            r[k]
            for k in ("both", "incidence", "oriented", "exact", "direction", "full")
        ]
