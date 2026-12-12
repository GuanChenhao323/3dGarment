"""Replay scored repairs to measure directed residuals at full precision, keeping legacy T2."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from compare_visible_repairs import pair
from predict_stitch_program import collect, digest, read, record_json
from score_stitch_program import ARMS, parse_output
from solve_local_seam_graph import solve_local
from trace_sparse_repairs import seam_checks

from sewable.check.seamline import seam_line_residual
from sewable.eval.sewability import spr_from_report
from sewable.gen.schema import text_to_pattern
from sewable.gen.stitch_program import compact


def measure(p, ops, report):
    checks = seam_checks(report["items"])
    stats = Counter()
    for op in ops:
        k = pair(*op[1:3])
        if k not in checks:
            continue
        kind = op[0]
        la, lb = [p.edge(tuple(v)).length() for v in op[1:3]]
        ids = checks[k]["ids"]
        if ids["type"] != kind or (
            kind != "seam_equal"
            and list(zip(ids["panels"], ids["edges"], strict=True))
            != list(map(tuple, op[1:3]))
        ):
            raise ValueError("Different declared relation or orientation")
        if not (abs(ids["La"] - la) <= 0.00051 and abs(ids["Lb"] - lb) <= 0.00051):
            raise ValueError("Length replay mismatch")
        err = seam_line_residual(kind, la, lb, op[3] if len(op) > 3 else None)
        failed = err > 3.0
        legacy = checks[k]["status"] == "fail"
        stats["n"] += 1
        stats["over"] += failed
        stats["legacy_fail"] += legacy
        stats["directed_only"] += failed and not legacy
        stats["legacy_only"] += legacy and not failed
        stats[kind] += 1
        stats[kind + "_over"] += failed
        if kind != "seam_equal":
            stats["reversed"] += la < lb
            stats["reversed_over"] += la < lb and failed
    return {
        key: stats[key]
        for key in (
            "n",
            "over",
            "legacy_fail",
            "directed_only",
            "legacy_only",
            "reversed",
            "reversed_over",
            "seam_equal",
            "seam_equal_over",
            "ease",
            "ease_over",
            "gather",
            "gather_over",
        )
    }


def replay(p, trace, m, declared):
    group = trace["arms"]
    arm = group[m]
    out = solve_local(p, arm["operations"]) if arm["operations"] else p
    if json.loads(compact(out.to_json())) != arm["pattern"]:
        raise ValueError("Replay geometry differs from the scored output")
    return measure(out, group[declared]["operations"], arm["report"])


def run(predictions, scores, out, bridge):
    protocol = read(scores / "protocol.json")
    if protocol["solver"] != digest(
        Path(__file__).with_name("solve_local_seam_graph.py")
    ):
        raise ValueError("Different solver")
    with (scores / "scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    if bridge:
        ranks = read(predictions / "protocol.json")["ranks"]
        expected = {
            (i, "bridge", m)
            for i in ranks
            for m in ("raw", "equal", "predicted", "declared_matched")
        }
        declared = "declared_matched"
        order = {i: h for i, h in zip(ranks, protocol["cases"], strict=True)}
    else:
        from score_stitch_program import METHODS

        manifest = read(predictions / "inputs.json")
        ranks = [c["rank"] for c in manifest["cases"]]
        expected = {(i, a, m) for i in ranks for a in ARMS for m in METHODS[a]}
        declared = "declared"
        answers = {}
        for arm in ARMS:
            config, texts = collect(predictions, arm, manifest)
            if protocol[arm] != config:
                raise ValueError("Different predictions")
            answers[arm] = dict(zip(ranks, texts, strict=True))
    index = {
        (
            int(r["rank"]),
            "bridge" if bridge else r["arm"],
            r["arm"] if bridge else r["method"],
        ): r
        for r in rows
    }
    if len(index) != len(rows) or set(index) != expected:
        raise ValueError("Incomplete scoring cohort")
    audit = []
    summaries = {}
    previous = None
    for (i, arm, m), r in index.items():
        if previous != (i, arm):
            previous = i, arm
            if bridge:
                path = predictions / f"case_{i:03d}.json"
                if digest(path) != order[i]:
                    raise ValueError("Changed generation")
                trace = read(scores / f"trace_{i:03d}.json")
                p = text_to_pattern(read(path)["raw"])[0]
            else:
                trace = read(scores / f"{arm}_{i:04d}.json")
                p = parse_output(answers[arm][i], arm)[0] if trace["arms"] else None
        row = {
            "rank": i,
            "arm": arm,
            "method": m,
            "status": r["status"],
            "t2": int(r["t2"]),
            "spr": 0,
            "strict_directed": 0,
            "original_complete": int(r["complete"]),
        }
        total = summaries.setdefault(arm + "_" + m, Counter())
        total["enrolled"] += 1
        if r["status"] in ("ok", "no_match"):
            report = trace["arms"][m]["report"]
            d = replay(p, trace, m, declared)
            row.update(d)
            row["spr"] = int(bool(row["t2"]) and spr_from_report(report))
            row["strict_directed"] = int(
                bool(int(r["strict"]))
                and d["n"] == int(r["matched"])
                and d["over"] == 0
            )
            total["graded"] += 1
            total.update(d)
        for k in ("t2", "spr", "strict_directed"):
            total[k] += row[k]
        audit.append(row)
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "scores": digest(scores / "scores.csv"),
            "code": digest(Path(__file__)),
            "protocol": digest(scores / "protocol.json"),
            "threshold_mm": 3,
        },
    )
    with (out / "directed.csv").open("x", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=list(max(audit, key=len)), lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(audit)
    record_json(out / "summary.json", summaries)
    print(compact(summaries))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("predictions", "scores", "out"):
        p.add_argument(name, type=Path)
    p.add_argument("--bridge", action="store_true")
    a = p.parse_args()
    run(a.predictions, a.scores, a.out, a.bridge)
