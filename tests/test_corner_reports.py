"""Reconcile S272 metrics with the baseline archive, CIs, and within-arm interventions."""

import csv

from experiments.structure import corner_stats as model
from tests.test_cross_attach_reports import ROOT, read


def data(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii") as f:
        return [
            {
                k: v
                if k in ("group", "arm", "stage", "control", "metric", "kind")
                else int(v)
                for k, v in row.items()
            }
            for row in csv.DictReader(f)
        ]


def test_corner_drawings():
    scores = {(v["group"], v["arm"], v["stage"]): v for v in data("corner_scores")}
    assert len(scores) == 54
    baseline = {
        (r["group"], r["policy"]): r
        for r in read("cross_reader_scores")
        if r["layout"] == "height"
    }
    for (g, a, stage), s in scores.items():
        n = model.SUPPORT[g]
        assert s["n"] == n == sum(s[k] for k in model.COUNTS[:4])
        assert (
            0
            <= s["exact_joint"]
            <= s["joint"]
            <= min(s["verified"], s["full_rule"], s["self_pass"])
        )
        assert s["verified"] <= min(s["t2"], s["complete"])
        assert s["exact"] == scores[g, "free_image", "raw"]["exact"]
        assert s["peak_um"] <= (0 if stage == "raw" else 10000)
        assert s["max_initial_shift_um"] >= s["mean_initial_shift_um"] >= 0
        if a.startswith("free_"):
            assert s["max_initial_shift_um"] == 0
            b = baseline[g, "raw" if stage == "raw" else a.removeprefix("free_")]
            for k in (
                *model.COUNTS,
                *model.CONT,
                *(model.EXTRA if stage == "final" else ()),
            ):
                assert s[k] == b[k]
        if a == "mode_image" and stage == "raw":
            m = scores[g, "coupled_mode", "raw"]
            assert all(
                s[k] == m[k]
                for k in (*model.COUNTS, *model.CONT, "max_initial_shift_um")
            )
        if stage == "final":
            raw = scores[g, a, "raw"]
            if raw["valid"] == s["valid"]:
                assert raw["over"] + s["harmed"] - s["fixed"] == s["over"]
                assert all(
                    raw[k] == s[k] for k in ("matched", "complete", "full_rule", "hits")
                )
    effects = data("corner_comparisons")
    assert len(effects) == 792
    for row in effects:
        g, a, b, stage, k = [
            row[m] for m in ("group", "arm", "control", "stage", "metric")
        ]
        u, v = [scores[g, m, stage] for m in (a, b)]
        n = row["n"]
        assert row["positive"] + row["negative"] <= n and row["lo"] <= row["hi"]
        if k in model.BINARY:
            diff = u[k] - v[k]
            assert diff == row["positive"] - row["negative"]
            num = 1000000 * diff
        else:
            num = u[k + "_sum"] - v[k + "_sum"]
        assert abs(row["delta"] * n - num) <= n / 2
    gates = data("corner_gate")
    for row in gates:
        a, b = "coupled_image", row["control"]
        [ci] = [
            r
            for r in effects
            if r["stage"] == "final"
            and r["group"] == "all"
            and r["arm"] == a
            and r["control"] == b
            and r["metric"] == "joint"
        ]
        f = model.gate(scores["all", a, "final"], scores["all", b, "final"], ci)
        assert row["pass"] == int(all(f.values())) and all(
            row[k] == v for k, v in f.items()
        )
        assert row["advance"] == int(
            all(
                z["pass"]
                for z in gates
                if z["control"] in ("free_image", "coupled_mode")
            )
        )


def test_stage_counts_and_ceiling():
    scores = data("corner_scores")
    stages = {
        (v["arm"], v["stage"]): v for v in data("corner_stages") if v["kind"] == "all"
    }
    for v in scores:
        if v["group"] != "all":
            continue
        stage = stages[v["arm"], v["stage"]]
        assert stage["unavailable"] == 0 and v["valid"] == 500
        assert v["self_pass"] == stage["satisfied"] and v["self_bad"] == stage["bad"]
    final = {
        r["arm"]: r for r in scores if r["stage"] == "final" and r["group"] == "all"
    }
    for k, n in (("coupled_image", 96), ("coupled_mode", 92), ("coupled_equal", 41)):
        assert final[k]["full_rule"] == final[k]["joint"] == n
    assert final["free_image"]["joint"] == 78
    assert final["late_image"]["joint"] == 95
    assert max(v["joint"] for v in scores if v["group"] == "novel") == 0
