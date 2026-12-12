"""Calibrate directed scoring on exact validation targets before evaluating generators."""

import argparse
import json
from collections import Counter
from itertools import islice
from pathlib import Path

from audit_seam_reach import write
from audit_stitch_novelty import records
from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from score_stitch_program import checked, matched_ops, parse_output, reference
from seam_reach import impossible
from solve_local_seam_graph import residual, solve_local

from sewable.check.seamline import seam_line_residual
from sewable.eval.metrics import panel_iou_cd
from sewable.eval.sewability import intent_transfer, t2_from_report
from sewable.gen.stitch_program import targets
from sewable.gen.train import target_of


def key(op):
    a, b = op[1:3]
    if op[0] == "seam_equal":
        a, b = pair(a, b)
    return op[0], tuple(a), tuple(b), tuple(op[3:])


def measure(p, ops, lengths):
    out = solve_local(p, ops)
    blocked = impossible(p, ops)
    details = []
    for j, op in enumerate(ops):
        a, b = map(tuple, op[1:3])
        raw = seam_line_residual(
            op[0], lengths[a], lengths[b], op[3] if len(op) > 3 else None
        )
        decoded = residual(p, op)
        solved = residual(out, op)
        if j in blocked and solved <= 3 or decoded <= 3 < solved:
            raise ValueError("Budget certificate or local guard failed")
        details.append(
            {
                "index": j,
                "kind": op[0],
                "pair": "".join(p.edge(r).kind[0] for r in (a, b)),
                "stored_mm": raw,
                "decoded_mm": decoded,
                "solved_mm": solved,
                "stored": int(raw > 3),
                "over": int(decoded > 3),
                "introduced": int(raw <= 3 < decoded),
                "cleared": int(decoded <= 3 < raw),
                "failed": int(solved > 3),
                "blocked": int(j in blocked),
            }
        )
    return out, details


def audit(i, text, ref):
    if text != targets(ref)["program"]:
        raise ValueError("Expected exact supervised answer")
    gt, truth = reference(ref)
    p, ops, err = parse_output(text, "program")
    if err or not ops:
        raise ValueError("Unscorable supervised program")
    lengths = {}
    for a, b, _, la, lb in json.loads(ref["geometry_text"])["stitches"]:
        lengths[tuple(a)] = la
        lengths[tuple(b)] = lb
    out, details = measure(p, ops, lengths)
    grade, info = intent_transfer(p, gt, truth, matching=panel_iou_cd(p, gt))
    if info["n_declared"]:
        raise ValueError("Self-grading")
    assigned = matched_ops(grade)
    missing = len(ops) - len(assigned)
    changed = len(set(map(key, assigned)) - set(map(key, ops)))
    row = dict(
        rank=i,
        matched=len(assigned),
        missing=missing,
        changed=changed,
        t2=int(t2_from_report(checked(p, grade)[0])),
        repaired_t2=int(t2_from_report(checked(out, grade)[0])),
        **{
            k: sum(d[k] for d in details)
            for k in ("stored", "over", "introduced", "cleared", "failed", "blocked")
        },
    )
    return row, [dict(rank=i, **d) for d in details]


def run(source, refs, out, pilot):
    manifest = read(source / "paired.json")
    path = source / "program.val.jsonl"
    if (
        manifest["smoke"]
        or manifest["sizes"]["val"] != 500
        or digest(path) != manifest["val"]["program"]["sha256"]
        or refs.name != "sft.val.jsonl"
    ):
        raise ValueError("Use only the frozen validation split")
    n = 8 if pilot else 500
    cohort = list(islice(records(path), n))
    wanted = {x["garment_id"] for x in cohort}
    refs_found = [x for x in records(refs) if x["garment_id"] in wanted]
    truth = {x["garment_id"]: x for x in refs_found}
    if len(wanted) != n or len(refs_found) != n or set(truth) != wanted:
        raise ValueError("Invalid reference coverage")
    out.mkdir(parents=True, exist_ok=False)
    record_json(
        out / "protocol.json",
        {
            "source": digest(path),
            "reference": digest(refs),
            "n": n,
            "code": {
                k: digest(Path(__file__).with_name(k + ".py"))
                for k in (
                    "audit_program_targets",
                    "score_stitch_program",
                    "seam_reach",
                    "solve_local_seam_graph",
                )
            },
        },
    )
    rows = []
    seams = []
    for i, x in enumerate(cohort, 1):
        r = truth[x["garment_id"]]
        if (
            x["split"] != "val"
            or r["split"] != "val"
            or any(x[k] != r[k] for k in ("images", "design_id"))
        ):
            raise ValueError("Wrong validation design")
        row, details = audit(i, target_of(x), r)
        rows.append(row)
        seams.extend(details)
        if i % 50 == 0:
            print(i, flush=True)
    write(out / "cases.csv", rows)
    write(out / "seams.csv", seams)
    summary = {
        "n": n,
        "seams": len(seams),
        "total": {k: sum(r[k] for r in rows) for k in rows[0] if k != "rank"},
        "designs": {k: sum(bool(r[k]) for r in rows) for k in rows[0] if k != "rank"},
        "failures": dict(Counter(d["kind"] for d in seams if d["over"])),
    }
    record_json(out / "summary.json", summary)
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "refs", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
