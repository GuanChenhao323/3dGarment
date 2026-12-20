from experiments.structure.evaluate_atomic import ALL, decision
from experiments.structure.plot_atomic import ROOT, figure
from tests.test_plan_evidence_tables import read


def test_atomic_outputs():
    counts = {(r["support"], r["method"]): r for r in read("atomic_counts")}
    changes = {(r["support"], r["method"]): r for r in read("atomic_changes")}
    assert len(changes) == len(counts) == 21
    assert [decision(counts)] == read("atomic_gate")
    for (tag, m), v in counts.items():
        a = changes[tag, m]
        assert a["n"] == v["n"] == v["valid"] + a["failed"]
        assert a["under"] + a["over"] + v["stitches"] == v["valid"]
        assert a["too_few"] + a["too_many"] + v["panels"] == v["valid"]
        assert v["wrong_counts"] + v["wrong_links"] + v["incidence"] == v["valid"]
        assert (
            v["valid"]
            >= v["both"]
            >= v["incidence"]
            >= v["oriented"]
            >= v["kind"]
            >= v["direction"]
            >= v["full"]
        )
        assert a["named_exact"] <= v["exact"] <= v["oriented"]
        assert (
            max(a["new_mask"], a["new_bundle"])
            <= a["new"]
            <= a["new_mask"] + a["new_bundle"]
        )
        if m in ("typed", "coupled", "bundles"):
            assert not a["new"]
        if m == "masks":
            assert not a["new_mask"]
    pairs = read("atomic_pairs")
    assert len(pairs) == 126
    for r in pairs:
        tag, m, k = r["support"], r["baseline"], r["metric"]
        assert r["gain"] - r["loss"] == counts[tag, "free"][k] - counts[tag, m][k]
    assert set(ALL) == {m for _, m in counts}
    b = changes["novel", "coupled"]
    assert [
        b[k]
        for k in (
            "too_few",
            "too_many",
            "missing",
            "extra",
            "same_names",
            "names_wrong_count",
        )
    ] == [14, 3, 73, 22, 22, 15]


def test_atomic_support():
    coverage = {(r["support"], r["group"]): r for r in read("atomic_coverage")}
    stats = {(r["support"], r["level"]): r for r in read("atomic_limits")}
    assert len(coverage) == len(stats) == 12
    for (tag, level), s in stats.items():
        assert (
            s["old"] + s["added"] - s["lost"]
            == s["single"]
            == s["selected"] + s["missed_available"]
        )
        assert s["selected_added"] <= min(s["added"], s["selected"])
        if level != "structure":
            continue
        a = coverage[tag, "all"]
        assert s["old"] >= a["can_bundles"] and s["single"] >= a["can_free"]
        assert a["can_bundles"] <= a["can_masks"] <= a["can_free"] <= a["n"]
        for k, v in a.items():
            if isinstance(v, int):
                assert v == sum(
                    coverage[tag, g][k] for g in ("supported", "added", "missing")
                )
    for r in read("atomic_exclusions"):
        s = stats[r["support"], "structure"]
        assert s["n"] - s["old"] == r["n"] >= r["old_sewn"] >= r["old_exact"]
        assert r["single"] == s["added"] and r["selected"] == s["selected_added"]
    assert figure() == (ROOT / "paper" / "atomic_edges.svg").read_text(encoding="utf8")


def test_pair_losses_and_reduced_runs():
    stats = {(r["support"], r["method"]): r for r in read("atom_pair_rules")}
    summary = read("atom_pair_effects")
    grades = {(r["support"], r["method"]): r for r in read("atomic_counts")}
    for r in summary:
        t = r["support"]
        assert (
            r["gains"] - r["losses"]
            == grades[t, r["after"]]["incidence"] - grades[t, r["before"]]["incidence"]
        )
        assert (
            r["lost_roster_mismatch"] + r["lost_seam_total"] + r["lost_other"]
            == r["losses"]
        )
        assert r["loss_blocked"] <= min(stats[t, r["after"]]["blocked"], r["losses"])
    for r in stats.values():
        assert r["conflict"] + r["companion"] - r["both"] <= r["blocked"] <= r["novel"]
    a = summary[0]
    ab = read("atom_pair_support")[0]
    assert (
        int(2 * a["loss_blocked"] >= a["losses"] and ab["kept"] > 0)
        == read("atom_pair_gate")[0]["decode"]
    )
    allrows, parallel, other = read("atom_runs")
    for k, v in allrows.items():
        if k != "group":
            assert v == parallel[k] + other[k]
    assert allrows["n"] == a["same_correct_seams_wrong"]
    assert allrows["mixed_order"] <= allrows["order"] <= allrows["n"]


def test_atomic_paper_tables():
    rows = [
        [p.strip() for p in line.strip("|").split("|")]
        for line in (ROOT / "docs" / "atomic-edges-results.md")
        .read_text(encoding="utf8")
        .splitlines()
        if line.startswith("|") and not line.startswith("|---")
    ]
    counts = {(r["support"], r["method"]): r for r in read("atomic_counts")}
    for row, m in zip(rows[1:8], ALL, strict=True):
        assert list(map(int, row[1:])) == [
            counts["all", m][k]
            for k in ("both", "incidence", "oriented", "exact", "direction", "full")
        ] + [counts["novel", m][k] for k in ("incidence", "full")]
    limits = [
        r
        for r in read("atomic_limits")
        if r["support"] == "all" or (r["support"] == "novel" and r["level"] != "kind")
    ]
    for row, q in zip(rows[9:], limits, strict=True):
        assert list(map(int, row[1:])) == [
            q[k] for k in ("old", "single", "added", "lost", "selected")
        ]
