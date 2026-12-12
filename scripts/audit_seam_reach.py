"""Evaluate reachability of the matched declarations on archived image outputs only."""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np
from audit_stitch_novelty import ARCHIVE, ordered, records
from predict_stitch_program import digest, read, record_json
from score_stitch_program import checked, matched_ops, reference
from seam_reach import bound, locked
from solve_local_seam_graph import residual, solve_local

from sewable.eval.metrics import panel_iou_cd
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.schema import text_to_pattern

PILOT = (*range(1, 13), 53, 291)


def inputs(root, audit, pilot):
    raw = root / "pilot4b/geomonly/raw.jsonl"
    refs = root / "sft/freeze_v2_len/sft.test.jsonl"
    meta = read(audit / "all/protocol.json")
    if (
        digest(raw) != ARCHIVE
        or digest(refs) != meta["reference"]
        or digest(audit / "all/scores.csv")
        != digest(Path("reports/generated_correspondence_453.csv"))
    ):
        raise ValueError("Archive changed")
    xs = list(records(raw))
    wanted = {x["garment_id"] for x in xs}
    truth = {r["garment_id"]: r for r in records(refs) if r["garment_id"] in wanted}
    if len(xs) != 453 or len(wanted) != 453 or len(truth) != 452:
        raise ValueError("Wrong cohort")
    for x, row in zip(xs, ordered(audit / "all/scores.csv"), strict=True):
        i = int(row["rank"])
        if pilot and i not in PILOT:
            continue
        p = text_to_pattern(x["text"])[0]
        r = truth.get(x["garment_id"])
        status = (
            "generation_rejected"
            if p.meta["rejected"]
            else "missing_reference" if r is None else "ok"
        )
        if status != row["status"]:
            raise ValueError("Status mismatch")
        if status != "ok":
            yield i, status, None
            continue
        gt, graph = reference(r)
        geom = panel_iou_cd(p, gt)
        grade, info = intent_transfer(p, gt, graph, matching=geom)
        ops = matched_ops(grade)
        if (
            len(ops) != int(row["base_matches"])
            or len(ops) != info["n_gt_match"]
            or info["n_declared"]
        ):
            raise ValueError("Matching changed")
        yield i, status, (p, gt, geom, grade, ops)


def replay(i, case):
    p, gt, _geom, grade, ops = case
    q = solve_local(p, ops)
    pinned = locked(p)
    report, _, keys = checked(q, grade)
    complete = int(len(ops) == len(gt.stitches) == len(p.stitches) > 0)
    t2 = int(bool(ops) and len(keys) == len(p.stitches) and t2_from_report(report))
    before = np.array([residual(p, x) for x in ops])
    after = np.array([residual(q, x) for x in ops])
    if np.any((before <= 3) & (after > 3)):
        raise ValueError("Guard failed")
    details = []
    for j in np.flatnonzero(before > 3):
        op = ops[j]
        low = bound(p, op, pinned)
        if low > after[j] + 1e-6:
            raise ValueError("Observed result violates length envelope")
        details.append(
            {
                "rank": i,
                "index": int(j),
                "kind": op[0],
                "pair": "".join(type(p.edge(tuple(r))).__name__[0] for r in op[1:3]),
                "initial_mm": before[j],
                "after_mm": after[j],
                "lower_mm": low,
                "impossible": int(low > 3.000001),
                "failed": int(after[j] > 3),
            }
        )
    cert = sum(r["impossible"] for r in details)
    failed = int((after > 3).sum())
    return (
        {
            "complete": complete,
            "t2": t2,
            "strict": t2 * complete,
            "matched": len(ops),
            "over": len(details),
            "failed": failed,
            "impossible": cert,
            "unresolved": failed - cert,
            "all_matched_pass": int(bool(ops) and failed == 0),
            "uncertain_only": int(failed > 0 and cert == 0),
            "directed_complete": int(complete and failed == 0),
            "ceiling": int(complete and cert == 0),
        },
        details,
    )


def write(path, rows):
    with path.open("x", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def run(root, audit, out, pilot):
    out.mkdir(exist_ok=False, parents=True)
    record_json(
        out / "protocol.json",
        {
            "script": digest(Path(__file__)),
            "reach": digest(Path(__file__).with_name("seam_reach.py")),
            "solver": digest(Path(__file__).with_name("solve_local_seam_graph.py")),
            "scores": digest(audit / "all/scores.csv"),
            "archive": ARCHIVE,
            "reference": digest(root / "sft/freeze_v2_len/sft.test.jsonl"),
            "ranks": list(PILOT if pilot else range(1, 454)),
            "budget": 10,
            "tolerance": 3,
        },
    )
    data = []
    details = []
    for i, status, case in inputs(root, audit, pilot):
        if not case:
            data.append({"rank": i, "status": status})
            continue
        row, bad = replay(i, case)
        data.append({"rank": i, "status": status, **row})
        details.extend(bad)
        if i % 50 == 0:
            print(i, flush=True)
    summary = {
        "status": dict(Counter(r["status"] for r in data)),
        **{k: sum(r.get(k, 0) for r in data) for k in list(data[0])[2:]},
    }
    for r in data:
        if r["status"] != "ok":
            r.update(dict.fromkeys(list(data[0])[2:], 0))
    write(out / "cases.csv", data)
    write(out / "violations.csv", details)
    record_json(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "audit", "out"):
        p.add_argument(key, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
