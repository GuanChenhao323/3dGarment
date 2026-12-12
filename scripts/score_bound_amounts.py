"""Score previously predicted gather factors on the frozen E0 match map. Keep all failures."""

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
from audit_seam_reach import ARCHIVE, PILOT, write
from audit_stitch_novelty import ordered, records
from bind_gather_amounts import MODES, role
from compare_visible_repairs import pair
from predict_stitch_program import digest, read, record_json
from score_stitch_program import checked, matched_ops
from solve_local_seam_graph import residual, solve_local

from sewable.core.constraints import Constraint, ConstraintGraph
from sewable.eval.sewability import t2_from_report
from sewable.gen.schema import text_to_pattern
from sewable.gen.stitch_program import compact


def restore_grade(p, rows):
    g = ConstraintGraph()
    for j, (s, row) in enumerate(zip(p.stitches, rows, strict=True)):
        if tuple(map(tuple, row["stitch"])) != (s.a, s.b):
            raise ValueError("Different seam")
        kind, *tail = row["observed"]["base"]
        meta = {"source": "gt_match", "stitch": j}
        a, b = s.a, s.b
        args = {}
        if kind.startswith("no_"):
            kind = "seam_equal"
            meta.update(source="unmatched", intent_missing=True)
        elif kind != "seam_equal":
            side, value = tail
            if kind not in ("gather", "ease") or side not in (0, 1):
                raise ValueError("Unknown declaration")
            if side:
                a, b = b, a
            args["r" if kind == "gather" else "r_max"] = value
        args.update(a=a, b=b)
        c = Constraint(kind, args, "derived", meta=meta)
        c.id = f"d:{j}"
        g.add(c)
    return g


def parameter_counts(ops, truth):
    h = {role(op): op[3] for op in ops if op[0] == "gather"}
    gt = {role(op): op[3] for op in truth if op[0] == "gather"}
    errors = [abs(gt[k] - h[k]) for k in sorted(gt.keys() & h.keys())]
    return {
        "gather": len(gt),
        "called": len(h),
        "eligible": len(errors),
        "close": sum(v <= 0.05 for v in errors),
        "error_micro": round(sum(errors) * 1e6),
    }


def metrics(q, grade, truth, keys, complete):
    bad = {j for j, op in enumerate(truth) if residual(q, op) > 3}
    report, _, seen = checked(q, grade)
    t2 = int(bool(truth) and seen == keys and t2_from_report(report))
    return bad, t2, int(complete and not bad)


def evaluate(p, grade, plans, base, top):
    truth = matched_ops(grade)
    keys = {pair(s.a, s.b) for s in p.stitches}
    complete = int(base["complete"])
    raw, t2, _ = metrics(p, grade, truth, keys, complete)
    if (
        len(truth) != int(base["matched"])
        or len(raw) != int(base["over"])
        or t2 != int(top["t2"])
        or len(keys) != len(p.stitches)
    ):
        raise ValueError("Reference map changed")
    gidx = {j for j, t in enumerate(truth) if t[0] == "gather"}
    previous = plans["image"]
    variants = {}
    scores = {}
    trace = {}
    for name in MODES:
        ops = plans[name]
        if [pair(*op[1:3]) for op in ops] != sorted(keys) or any(
            a[:3] != b[:3]
            or (a[0] != "gather" and a != b)
            or (a[0] == "gather" and not 1.1 <= a[3] < math.inf)
            for a, b in zip(ops, previous, strict=True)
        ):
            raise ValueError("Unexpected intervention")
        changed = sum(a != b for a, b in zip(ops, previous, strict=True))
        key = compact(ops)
        if key in variants:
            parent = variants[key]
            scores[name] = dict(scores[parent])
            trace[name] = {"same_as": parent}
            continue
        variants[key] = name
        row = Counter(parameter_counts(ops, truth))
        row.update(
            changed=changed, matched=len(truth), before=len(raw), complete=complete
        )
        try:
            q = solve_local(p, ops) if ops else p
        except (
            ArithmeticError,
            ValueError,
            RuntimeError,
            np.linalg.LinAlgError,
        ) as exc:
            trace[name] = {"error": str(exc)}
            row["solver_failed"] = 1
            scores[name] = dict(row)
            continue
        motion = max(
            np.abs(q.panels[n].vertices - v.vertices).sum(axis=1).max()
            for n, v in p.panels.items()
        )
        if not motion <= 10.00001 or keys != {pair(s.a, s.b) for s in q.stitches}:
            raise ValueError("Changed topology or movement")
        bad, ok, directed = metrics(q, grade, truth, keys, complete)
        row.update(
            t2=ok,
            strict=ok * complete,
            directed=directed,
            exact_directed=directed * int(top["same_exact"]),
            over=len(bad),
            fixed=len(raw - bad),
            harmed=len(bad - raw),
            gather_over=len(bad & gidx),
            gather_fixed=len((raw - bad) & gidx),
            gather_harmed=len((bad - raw) & gidx),
            motion_um=round(motion * 1000),
            solver_failed=0,
        )
        scores[name] = dict(row)
        trace[name] = {
            "bad": sorted(bad),
            "vertices": {
                n: v.vertices.tolist()
                for n, v in q.panels.items()
                if not np.array_equal(v.vertices, p.panels[n].vertices)
            },
        }
    return scores, trace


def run(root, audit, plans, out, pilot):
    raw = root / "pilot4b/geomonly/raw.jsonl"
    meta = read(plans / "protocol.json")
    if (
        digest(raw) != ARCHIVE
        or digest(plans / "plans.json") != meta["plans"]
        or meta["pilot"] != pilot
        or digest(audit / "all/scores.csv")
        != digest(Path("reports/generated_correspondence_453.csv"))
    ):
        raise ValueError("Unfrozen evaluation")
    out.mkdir(parents=True, exist_ok=False)
    wanted = list(PILOT if pilot else range(1, 454))
    proposals = read(plans / "plans.json")
    if [r["rank"] for r in proposals] != wanted:
        raise ValueError("Wrong ranks")
    table = {r["rank"]: r for r in proposals}
    h = hashlib.sha256()
    counts = []
    for i, (x, base, top) in enumerate(
        zip(
            records(raw),
            ordered(Path("reports/generated_reach_453.csv")),
            ordered(Path("reports/generated_novelty_453.csv")),
            strict=True,
        ),
        1,
    ):
        if i not in table:
            continue
        status = base["status"]
        if status != top["status"]:
            raise ValueError("Wrong status")
        if status == "ok":
            path = audit / "all" / f"case_{i:03d}.json"
            obs = read(path)
            h.update(bytes.fromhex(digest(path)))
            if obs["id"] != x["id"]:
                raise ValueError("Shifted cohort")
            p = text_to_pattern(x["text"])[0]
            g = restore_grade(p, obs["seams"])
            scores, trace = evaluate(p, g, table[i], base, top)
            record_json(out / f"trace_{i:03d}.json", json.loads(compact(trace)))
        else:
            scores = {name: {} for name in MODES}
        for name in MODES:
            counts.append({"rank": i, "status": status, "method": name, **scores[name]})
        if i % 50 == 0:
            print(i, flush=True)
    if len(counts) != len(MODES) * len(wanted):
        raise ValueError("Missing cases")
    cols = list(max(counts, key=len))
    write(out / "cases.csv", [{k: r.get(k, 0) for k in cols} for r in counts])
    record_json(
        out / "protocol.json",
        {
            "predictions": digest(plans / "protocol.json"),
            "source": ARCHIVE,
            "refs": h.hexdigest(),
            "script": digest(Path(__file__)),
            "solver": digest(Path(__file__).with_name("solve_local_seam_graph.py")),
        },
    )
    print("complete", len(counts))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "audit", "plans", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--pilot", action="store_true")
    run(**vars(p.parse_args()))
