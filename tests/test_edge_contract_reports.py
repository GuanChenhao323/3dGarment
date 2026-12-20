from experiments.structure.evaluate_edge_contracts import decision
from experiments.structure.plot_edge_contracts import ROOT, figure
from tests.test_plan_evidence_tables import read


def test_contract_reports():
    scores = {(r["support"], r["method"]): r for r in read("contract_counts")}
    assert len(scores) == 21 and [decision(scores)] == read("contract_gate")
    pairs = read("contract_pairs")
    assert len(pairs) == 126
    for r in pairs:
        s, k = r["support"], r["metric"]
        a, b = scores[s, "coupled"], scores[s, r["baseline"]]
        assert r["gain"] - r["loss"] == a[k] - b[k]
        assert r["lo_ppm"] <= r["delta_ppm"] <= r["hi_ppm"]
    changes = read("contract_changes")
    assert len(changes) == 36
    for (tag, m), r in scores.items():
        assert r["valid"] == r["wrong_counts"] + r["wrong_links"] + r["incidence"]
        assert (
            r["n"]
            >= r["valid"]
            >= r["both"]
            >= r["incidence"]
            >= r["oriented"]
            >= r["kind"]
            >= r["direction"]
            >= r["full"]
        )
        if m == "coupled":
            continue
        seg = [v for v in changes if v["support"] == tag and v["baseline"] == m]
        assert len(seg) == 2 and sum(v["n"] for v in seg) == r["n"]
        for k in ("both", "incidence", "direction", "full"):
            assert sum(v["new_" + k] for v in seg) == scores[tag, "coupled"][k]
            assert sum(v["base_" + k] for v in seg) == r[k]
        assert all(v["new_target"] == v["base_target"] for v in seg)
        if tag == "all":
            assert sum(v["new_target"] for v in seg) == 14266


def test_privileged_rank_probe():
    scores = {(r["support"], r["method"]): r for r in read("contract_counts")}
    probe = {(r["support"], r["arm"]): r for r in read("rank_probe_counts")}
    assert len(probe) == 9
    for (tag, m), r in probe.items():
        assert 2 * r["pairs"] == r["endpoints"] >= r["correct"] + r["missing"]
        assert r["correct"] >= 2 * r["both_correct"]
        assert r["counts_wrong"] + r["connections_wrong"] + r["incidence"] == r["valid"]
        if m == "coupled":
            for k in (
                "valid",
                "both",
                "incidence",
                "oriented",
                "exact",
                "kind",
                "direction",
                "full",
            ):
                assert scores[tag, m][k] == r[k]
        for k in (
            "pairs",
            "endpoints",
            "missing",
            "correct",
            "both_correct",
            "all_correct",
            "ties",
        ):
            assert r[k] == probe[tag, "coupled"][k]
    changes = read("rank_probe_changes")
    assert len(changes) == 48
    for r in changes:
        t, m, k = r["support"], r["baseline"], r["metric"]
        assert r["gains"] - r["losses"] == probe[t, "correct"][k] - probe[t, m][k]
        assert 0 <= r["gains_on_correct_graph"] <= r["gains"]
    assert figure() == (ROOT / "paper" / "edge_roles.svg").read_text(encoding="utf8")


def test_report_has_exact_counts():
    from experiments.structure.evaluate_edge_contracts import ALL

    tables = [
        [part.strip() for part in line.strip("|").split("|")]
        for line in (ROOT / "docs" / "edge-contracts-results.md")
        .read_text(encoding="utf8")
        .splitlines()
        if line.startswith("|") and not line.startswith("|---")
    ]
    data = {(r["support"], r["method"]): r for r in read("contract_counts")}
    for r, m in zip(tables[1:8], ALL, strict=True):
        assert list(map(int, r[1:])) == [
            data["all", m][k]
            for k in ("both", "incidence", "oriented", "exact", "direction", "full")
        ] + [data["novel", m][k] for k in ("incidence", "full")]
    probe = {(r["support"], r["arm"]): r for r in read("rank_probe_counts")}
    for r, (tag, m) in zip(
        tables[9:],
        [(tag, m) for tag in ("all", "novel") for m in ("coupled", "correct", "wrong")],
        strict=True,
    ):
        assert list(map(int, r[2:])) == [
            probe[tag, m][k]
            for k in ("both", "incidence", "oriented", "direction", "full")
        ]
