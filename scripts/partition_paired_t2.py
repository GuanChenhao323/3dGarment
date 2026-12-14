"""Reconcile two paths from raw geometry to projected programs on sealed validation scores."""

import argparse
import csv
import hashlib
import sys
from pathlib import Path

from predict_stitch_program import collect, digest, read
from score_stitch_program import METHODS, summarize

from sewable.gen.stitch_program import ARMS, compact

EDGES = (
    ("geometry_raw", "program_predicted"),
    ("geometry_raw", "program_raw"),
    ("program_raw", "program_equal"),
    ("program_equal", "program_predicted"),
    ("geometry_raw", "geometry_equal"),
    ("geometry_equal", "program_equal"),
)


def split(r):
    a, b = r["geometry_raw"], r["program_raw"]
    if any(v["status"] == "generation_rejected" for v in (a, b)):
        return "rejected"
    return ("neither", "geometry_only", "program_only", "both")[
        a["complete"] + 2 * b["complete"]
    ]


def partitions(designs):
    result = []
    for part in ("all", "both", "geometry_only", "program_only", "neither", "rejected"):
        seq = [d for d in designs if part == "all" or split(d) == part]
        for key in ("t2", "strict"):
            deltas = []
            for x, y in EDGES:
                diffs = [r[y][key] - r[x][key] for r in seq]
                deltas.append(sum(diffs))
                result.append(
                    {
                        "support": part,
                        "n": len(seq),
                        "metric": key,
                        "start": x,
                        "end": y,
                        "start_pass": sum(r[x][key] for r in seq),
                        "end_pass": sum(r[y][key] for r in seq),
                        "gain": diffs.count(1),
                        "loss": diffs.count(-1),
                        "net": sum(diffs),
                    }
                )
            if deltas[0] != sum(deltas[1:4]) or deltas[0] != sum(deltas[3:]):
                raise ValueError("Broken paired decomposition")
    return result


def assemble(rows, n):
    designs = [{} for _ in range(n)]
    for v in rows:
        if not 1 <= v["rank"] <= n or v["method"] not in METHODS[v["arm"]]:
            raise ValueError("Wrong row")
        d = designs[v["rank"] - 1]
        label = v["arm"] + "_" + v["method"]
        if (
            label in d
            or (v["max_l1_mm"] or 0) > 10.00001
            or v["strict"] != v["t2"] * v["complete"]
        ):
            raise ValueError("Row drift")
        d[label] = v
    for d in designs:
        for a in ARMS:
            group = [d[a + "_" + m] for m in METHODS[a]]
            for k in ("complete", "matched", "n_gt", "n_pred", "missing", "unmatched"):
                if len({r[k] for r in group}) != 1:
                    raise ValueError("Changed initial correspondences")
        if len({r["n_gt"] for r in d.values()}) != 1:
            raise ValueError("Different reference")
    return designs


def run(pred, smoke):
    inputs = read(pred / "inputs.json")
    n = len(inputs["cases"])
    if inputs["split"] != "val" or n not in ((8,) if smoke else (8, 500)):
        raise ValueError("Development only")
    grade = (pred.parent / "score_validation8") if smoke else pred / "grade"
    proof = read(grade / "protocol.json")
    if not smoke:
        stamp = read(pred / "graded.json")
        if (
            stamp["n"] != n
            or stamp["scores"] != digest(grade / "scores.csv")
            or stamp["protocol"] != digest(grade / "protocol.json")
        ):
            raise ValueError("Unsealed scores")
    for j, arm in enumerate(ARMS):
        rec, answers = collect(pred, arm, inputs)
        if (
            rec != proof[arm]
            or hashlib.sha256(compact(answers).encode()).hexdigest()
            != proof["texts"][j]
        ):
            raise ValueError("Wrong predictions")
    with (grade / "scores.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for k, v in row.items():
            if k not in ("arm", "status", "method"):
                row[k] = (
                    None
                    if not v
                    else float(v)
                    if k in ("iou", "f1", "cd_mm", "max_l1_mm")
                    else int(v)
                )
    if summarize(rows, n) != read(grade / "summary.json"):
        raise ValueError("Summary drift")
    result = partitions(assemble(rows, n))
    writer = csv.DictWriter(sys.stdout, fieldnames=list(result[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("pred", type=Path)
    ap.add_argument("--smoke", action="store_true")
    run(**vars(ap.parse_args()))
