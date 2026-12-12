"""Count residual T2 failures after the diagnostic gather-ratio intervention."""

import argparse
import csv
from collections import Counter
from pathlib import Path

from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from trace_sparse_repairs import seam_checks


def failures(detail, oracle):
    bad = Counter()
    for k, v in seam_checks(detail["report"]["items"]).items():
        if v["status"] == "fail":
            bad[oracle.get(k, "unmatched")] += 1
    return bad


def run(scores, diagnosis):
    meta = read(diagnosis / "protocol.json")
    if digest(scores / "scores.csv") != meta["scores"]:
        raise ValueError("Different score file")
    with (scores / "scores.csv").open() as f:
        baseline = {
            int(r["rank"]): r for r in csv.DictReader(f) if r["arm"] == "predicted"
        }
    with (diagnosis / "diagnostic.csv").open() as f:
        diagnostic = list(csv.DictReader(f))
    valid = {i for i, r in baseline.items() if r["status"] in ("ok", "no_match")}
    if (
        len(baseline) != meta["n"]
        or len(diagnostic) != len(valid)
        or {int(r["rank"]) for r in diagnostic} != valid
    ):
        raise ValueError("Diagnostic denominator mismatch")
    rows = []
    for r in diagnostic:
        i = int(r["rank"])
        name = f"trace_{i:03d}.json"
        old = read(scores / name)["arms"]
        new = read(diagnosis / name)
        oracle = {pair(*op[1:3]): op[0] for op in old["declared_matched"]["operations"]}
        if len(oracle) != int(baseline[i]["matched"]):
            raise ValueError("Reference coverage changed")
        counts = {
            "before": failures(old["predicted"], oracle),
            "after": failures(new, oracle),
        }
        row = {
            "rank": i,
            "changed": int(r["changed"]),
            "direct": int(r["recovered_direct"]),
            "t2_before": int(r["before_t2"]),
            "t2_after": int(r["t2"]),
            "missing_reference_stitches": int(baseline[i]["n_gt"]) - len(oracle),
            "unmatched_output_stitches": int(baseline[i]["unmatched"]),
        }
        for side, c in counts.items():
            for kind in ("seam_equal", "ease", "gather", "unmatched"):
                row[f"{side}_{kind}"] = c[kind]
        row["only_unmatched_fails"] = int(
            counts["after"]["unmatched"] > 0
            and counts["after"]["unmatched"] == sum(counts["after"].values())
        )
        rows.append(row)
    stats = {"enrolled": meta["n"], "statuses": meta["status"]}
    for group, selected in (
        ("graded", rows),
        ("changed", [x for x in rows if x["changed"]]),
        ("direct", [x for x in rows if x["direct"]]),
    ):
        stats[group] = {
            "n": len(selected),
            **{k: sum(x[k] for x in selected) for k in rows[0] if k != "rank"},
        }
    with (diagnosis / "remaining.csv").open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    record_json(diagnosis / "remaining.json", stats)
    print(stats["changed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scores", type=Path)
    p.add_argument("diagnosis", type=Path)
    a = p.parse_args()
    run(a.scores, a.diagnosis)
