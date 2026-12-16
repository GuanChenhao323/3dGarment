"""Conservation checks for the anonymous jacket aggregates."""

import csv
from pathlib import Path


def table(tag):
    with (Path(__file__).resolve().parents[1] / "reports" / f"jacket_{tag}.csv").open(
        encoding="ascii", newline=""
    ) as stream:
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in row.items()}
            for row in csv.DictReader(stream)
        ]


def test_jacket_counts():
    results = {r["method"]: r for r in table("count_scores")}
    assert len(results) == 27
    for k, r in results.items():
        assert (
            sum(
                r[f]
                for f in (
                    "generation_rejected",
                    "relation_rejected",
                    "solver_failed",
                    "scored",
                )
            )
            == r["n"]
            == 16
        )
        assert (
            r["exact"]
            <= r["order"]
            <= r["adjacent"]
            <= r["stitch_count"]
            <= r["scored"]
        )
        assert r["low_complete"] <= r["complete"] <= r["high_complete"] <= r["scored"]
        assert r["low"] <= r["matched"] <= r["high"] <= r["gt_links"] == 64
        assert r["cut"] <= r["scored"]
        if "_free_" in k:
            assert r["prior_same"] == 16
        else:
            assert r["three"] == 16
        if "_both_" in k:
            assert r["both"] == 16
    paired = table("count_pairs")
    assert (
        len({(r["method"], r["control"], r["metric"]) for r in paired})
        == len(paired)
        == 54
    )
    for r in paired:
        k = r["metric"]
        assert r["higher"] + r["lower"] + r["tied"] == r["n"] == 16
        diff = results[r["method"]][k] - results[r["control"]][k]
        if k.endswith("_ppm"):
            assert abs(diff - r["ppm"]) <= 1
        else:
            assert diff == r["higher"] - r["lower"]
            assert diff * 62500 == r["ppm"]
    for r in table("role_scores"):
        ref = results[r["method"] + "_raw"]
        assert (
            r["missing"] + r["unselected"] + r["wrong_pair"] + r["correct"]
            == r["joins"]
            == 64
        )
        assert r["correct"] == ref["matched"]
        assert ref["exact"] <= r["gaps"] <= r["order"] == ref["order"]
        assert ref["complete"] <= r["all_selected"] <= r["all_mapped"] <= r["n"] == 16


def test_jacket_inventory():
    support = table("support_scores")
    assert {r["split"]: r["n"] for r in support} == {"train": 10000, "val": 500}
    assert all(r["three"] == 0 for r in support)
    edits, transfer = [
        {r["support"]: r for r in table(k)} for k in ("edit_scores", "transfer_scores")
    ]
    for tag, r in edits.items():
        t = transfer[tag]
        assert (
            r["attempts"]
            == 2 * r["designs"]
            == sum(
                r[k]
                for k in ("direction_or_rule", "shape_or_length", "cut_failure", "ok")
            )
        )
        assert t["edits"] == r["ok"] == t["cut"]
        assert not t["changed"]
        assert t["sources"] <= r["usable_sources"] <= r["designs"]
        assert t["good"] == r["directed"]
        assert t["edits_exact"] <= min(t["edits_sizes"], t["edits_order"]) <= t["good"]
    t = transfer["source_clean"]
    (x,) = table("role_training")
    assert x["edits"] == t["good"] and x["sources"] == t["sources"]
    assert t["edits_exact"] <= x["matches"] <= t["edits_order"]
    assert (
        t["covered_exact"] <= x["covered"] <= t["covered_order"] <= x["targets"] == 16
    )


def test_selected_pairs():
    scores = {r["method"]: r for r in table("rewire_scores")}
    refs = {r["method"].split("_")[0]: r for r in table("role_scores")}
    assert len(scores) == 8
    for method, r in scores.items():
        arm = method.split("_")[0]
        old = refs[arm]
        if method.endswith("_raw"):
            assert r["matched"] == old["correct"]
        assert r["gaps"] <= r["order"] <= r["adjacent"] <= r["n"] == 16
        assert r["complete"] <= old["all_mapped"]
        assert 4 * r["complete"] <= r["matched"] <= r["joins"] - old["missing"]
    pairs = table("rewire_pairs")
    assert len(pairs) == 6
    for r in pairs:
        assert (
            r["delta"]
            == scores[r["method"]]["matched"] - scores[r["control"]]["matched"]
        )
        assert r["higher"] + r["tied"] + r["lower"] == r["n"] == 16


def test_panel_minima():
    caps = table("capacity_scores")
    assert {r["method"] for r in caps} == {"geometry", "program"}
    for r in caps:
        assert (r["small"], r["middle"], r["large"]) == (4, 4, 8)
        assert r["feasible"] == r["more"] == 0
        assert r["one"] + r["two"] == r["n"] == 16
        assert r["one"] + 2 * r["two"] == r["total"]
