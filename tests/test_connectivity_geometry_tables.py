import csv
from pathlib import Path


def records(name):
    with (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("reports", name + ".csv")
        .open(encoding="utf8") as f
    ):
        return [
            {k: int(v) if v.lstrip("-").isdigit() else v for k, v in r.items()}
            for r in csv.DictReader(f)
        ]


def test_geometric_partition_and_alignment():
    totals = {(r["group"], r["arm"]): r for r in records("joint_cut_totals")}
    timing = {
        (r["group"], r["arm"], r["stage"]): r for r in records("joint_timing_scores")
    }
    results = {(r["group"], r["arm"]): r for r in records("connectivity_geometry")}
    assert len(results) == 48
    for (g, k), r in results.items():
        assert r["n"] >= r["incidence"] >= r["oriented"] >= r["exact"]
        assert (
            r["joint"]
            >= r["joint_incidence"]
            >= r["joint_oriented"]
            >= r["joint_exact"]
        )
        if g in ("all", "novel"):
            groups = (
                ("external_new", "self_new", "multiple_new")
                if g == "novel"
                else ("novel", "familiar")
            )
            for m, x in r.items():
                if isinstance(x, int):
                    assert x == sum(results[b, k][m] for b in groups)
            if (g, k) in totals:
                src = totals[g, k]
            else:
                src = timing[g, "aa", "raw"] if k == "raw" else timing[g, k, "final"]
            for m in (
                "joint",
                "verified",
                "t1_fail",
                "full_rule",
                "complete",
                "t2",
                "strict",
                "generation_rejected",
                "solver_failed",
                "self_pass",
                "iou_ppm",
                "f1_ppm",
                "cd_um",
            ):
                assert r[m] == src.get(m + "_sum", src[m])
