"""Regression checks over public aggregates. No image, pattern or design ID is loaded."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "reports"


def table(stem):
    with (ROOT / (stem + ".csv")).open(encoding="utf8") as f:
        return [
            {k: int(v) if v.lstrip("-").isdecimal() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_source_replay():
    scores = {
        (r["support"], r["method"]): r for r in table("t2_sources_summary_pilot_32")
    }
    for r in scores.values():
        assert r["native"] - r["native_only"] + r["transfer_only"] == r["transferred"]
        assert r["transferred"] - r["gate_loss"] == r["independent"]
        assert r["independent"] - r["partial"] == r["strict"]
        assert (
            r["strict"]
            - r["cut_failure"]
            - r["original_directed_loss"]
            - r["rematch_loss"]
            == r["verified"]
        )
    for r in table("t2_sources_paired_pilot_32"):
        g = r["support"]
        k = r["endpoint"]
        assert r["higher"] + r["both"] == scores[g, "program_solved"][k]
        assert r["lower"] + r["both"] == scores[g, r["control"]][k]
        assert r["higher"] + r["lower"] + r["both"] + r["neither"] == r["n"]


def test_switches():
    rows = table("conditioned_switches_500")
    for r in rows:
        assert (
            sum(
                r[k]
                for k in ("new_repair", "protected", "lost_repair", "new_damage", "tie")
            )
            == r["matched"]
        )
    for r in table("program_use_conditioned_summary_500"):
        g = [t for t in rows if t["support"] == r["support"] and t["family"] == "all"]
        (t,) = [t for t in g if t["prediction"] == "all"]
        assert t["lost_repair"] + t["new_damage"] == r["harmed_vs_equal"]
        assert t["new_repair"] + t["protected"] == r["fixed_vs_equal"]
        assert sum(i["matched"] for i in g) == 2 * r["matched"]


def test_joint_consistency():
    scores = {
        (r["support"], r["source"], r["method"]): r
        for r in table("joint_intent_summary_500")
    }
    assert len(scores) == 42
    for r in table("program_use_joint_500"):
        g = r["support"]
        eq = scores[g, "program", "independent_equal"]
        p = scores[g, "program", "independent_visual_program"]
        assert r["matched"] == p["matched"] == eq["matched"]
        assert r["fixed_vs_equal"] - r["harmed_vs_equal"] == eq["over"] - p["over"]
        assert (
            r["stable_added"] - r["stable_lost"] == p["stable_cut"] - eq["stable_cut"]
        )
    contrasts = table("joint_intent_contrasts_500")
    assert len(contrasts) == 315
    for t in contrasts:
        g = t["support"]
        x = scores[g, t["source"], t["method"]]
        y = scores[g, t["control"], t["baseline"]]
        assert x["n"] == y["n"] == t["n"] == t["higher"] + t["lower"] + t["tied"]
        k = t["metric"]
        if k.endswith("_ppm"):
            assert abs(x[k] - y[k] - t["ppm"]) <= 1
        else:
            assert x[k] - y[k] == t["higher"] - t["lower"]


def test_exchange():
    for study in ("panel_exchange", "joint_exchange"):
        counts = table(study + "_summary_500")
        all_rows, seen, unseen = counts
        for r in counts:
            assert r["recovered"] <= r["fixed"]
            assert r["escaped"] <= r["harmed"]
            assert r["changed"] <= min(r["panels"], r["gain"])
        for k in (
            "fixed",
            "harmed",
            "changed",
            "panels",
            "gain",
            "recovered",
            "escaped",
        ):
            assert all_rows[k] == seen[k] + unseen[k]
        for t in table(study + "_paired_500"):
            assert t["higher"] + t["lower"] + t["tied"] == t["n"]
            if not t["metric"].endswith("_ppm"):
                assert t["new"] - t["old"] == t["higher"] - t["lower"]
            if t["control"] == "original":
                by = next(r for r in counts if r["support"] == t["support"])
                assert t["higher"] + t["lower"] <= by["changed"]
