"""Test a shared seam length decoder on the sealed serial image predictions."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from guard_cut_geometry import failures
from predict_stitch_program import digest, read, record_json
from replay_t2_sources import read_inputs
from score_coupled_images import displacement
from score_stitch_program import parse_output
from seam_fragments import signature
from shared_lengths import decode, materialize
from solve_local_seam_graph import residual
from summarize_visual_mates import write

from sewable.gen.stitch_program import compact

MODES = ("equal", "visual_geometry", "visual_program", "declared")
FIELDS = (
    "valid",
    "generation_rejected",
    "relation_rejected",
    "solver_failed",
    "matched",
    "complete",
    "no_match",
    "exact",
    "over",
    "fixed",
    "harmed",
    "directed",
    "t1_fail",
    "cut_directed",
    "moved",
    "fallback",
    "reduced",
    "curve_changes",
    "max_vertex_um",
)
PRED = MODES[:-1]


def plans(p, obj, rules):
    keys = sorted(pair(s.a, s.b) for s in p.stitches)
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate stitches")
    result = {"equal": [["seam_equal", *k] for k in keys]}
    for m in PRED[1:]:
        _, pred, _ = parse_output(compact({**obj, "relations": rules[m]}), "program")
        if pred is not None and [pair(*op[1:3]) for op in pred] != keys:
            raise ValueError("Rewired")
        result[m] = pred
    return result


def control(c):
    return c["paths"][c["paths"]["legal_program_source"]]["trace"]


def attempt(p, ops):
    if ops is None:
        return {"status": "relation_rejected"}
    try:
        _q, step = decode(p, ops)
    except (RuntimeError, ArithmeticError, np.linalg.LinAlgError) as exc:
        return {"status": "solver_failed", "reason": str(exc)}
    return {"status": "ok", "step": step}


def stats(p, result, ops, before, initial, base):
    v = dict.fromkeys(FIELDS, 0)
    if result["status"] != "ok":
        v[result["status"]] = 1
        return v
    step = result["step"]
    q = materialize(p, **step)
    bad = {j for j, op in enumerate(ops) if residual(q, op) > 3}
    issues = failures(q)
    motion = displacement(p, q)
    if motion > 10.00001 or issues - initial:
        raise ValueError("Unprotected movement")
    result["bad"] = sorted(bad)
    changed = sum(
        abs(step["factor"] * s["length"][i]) > 1e-7 and p.edge((name, i)).kind != "line"
        for name, s in step["solution"].items()
        for i in range(len(s["length"]))
    )
    ok = int(base["complete"] and not bad)
    v.update(
        valid=1,
        matched=len(ops),
        no_match=int(not ops),
        complete=base["complete"],
        exact=base["exact"],
        over=len(bad),
        fixed=len(before - bad),
        harmed=len(bad - before),
        directed=ok,
        t1_fail=int(bool(issues)),
        cut_directed=int(ok and not issues),
        moved=int(motion > 1e-7),
        max_vertex_um=round(motion * 1000),
        fallback=int(bool(step["solution"]) and step["factor"] == 0),
        reduced=int(0 < step["factor"] < 1),
        curve_changes=changed,
    )
    return v


def solve(i, d, r, c):
    if i != d["rank"] or i != r["rank"] or i != c["rank"] or d["status"] != r["status"]:
        raise ValueError("Wrong drawing")
    row = {"rank": i, "unseen": c["unseen"], "paths": {}}
    base = c["legal"]["program"]["raw"]
    if d["status"] != "ok":
        if base["valid"]:
            raise ValueError("Missing original")
        for m in MODES:
            row[m] = {**dict.fromkeys(FIELDS, 0), "generation_rejected": 1}
        return row
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    if not base["valid"]:
        raise ValueError("Unexpected original")
    initial = failures(p)
    cache = {}

    def apply(ops):
        key = compact(ops)
        if key not in cache:
            cache[key] = attempt(p, ops)
        return dict(cache[key])

    # Construct all deployable outputs before looking up reference operations.
    results = {m: apply(ops) for m, ops in plans(p, obj, r).items()}
    trace = control(c)
    ops = trace["oracle"]
    before = {j for j, t in enumerate(ops) if residual(p, t) > 3}
    if sorted(before) != trace["before"] or len(ops) != base["matched"]:
        raise ValueError("Changed original")
    results["declared"] = apply(ops)
    for m in MODES:
        row[m] = stats(p, results[m], ops, before, initial, base)
    if row["declared"]["harmed"]:
        raise ValueError("Harmed a declared seam")
    row["paths"] = results
    return row


def groups(rows):
    if [r["rank"] for r in rows] != list(range(1, len(rows) + 1)):
        raise ValueError("Missing designs")
    if len(rows) == 500 and sum(r["unseen"] for r in rows) != 111:
        raise ValueError("Changed subset")
    for tag in ("total", "seen", "unseen"):
        g = [r for r in rows if tag == "total" or r["unseen"] == int(tag == "unseen")]
        if g:
            yield tag, g


def summarize(rows):
    summary = []
    for tag, g in groups(rows):
        for m in MODES:
            total = Counter()
            for r in g:
                total.update(r[m])
            total["max_vertex_um"] = max(r[m]["max_vertex_um"] for r in g)
            if sum(total[k] for k in FIELDS[:4]) != len(g):
                raise ValueError("Dropped failure")
            summary.append(dict(support=tag, n=len(g), method=m, **total))
    return summary


def run(pred, grade, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    tables, n = read_inputs("serial", pred, grade, first)
    if n != (8 if first else 500):
        raise ValueError("Expected full model")
    out.mkdir(exist_ok=True, parents=True)
    helpers = signature(
        (
            "shared_lengths",
            "guard_cut_geometry",
            "solve_local_seam_graph",
            "score_coupled_images",
            "score_stitch_program",
            "replay_t2_sources",
            "summarize_visual_mates",
        )
    )
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers,
            "source": digest(pred / "protocol.json"),
            "grade": digest(grade / "protocol.json"),
            "geometry": digest(Path("sewable/core/geometry.py")),
            "budget_mm": 10,
        },
    )
    files = {}
    rows = []
    for i, (d, r) in enumerate(tables["program"][:n], 1):
        name = f"case_{i:03d}.json"
        path = out / name
        source = grade / name
        c = read(source)
        if not path.exists():
            row = solve(i, d, r, c)
            row["source"] = digest(source)
            record_json(path, json.loads(compact(row)))
        row = read(path)
        if (
            i != row["rank"]
            or row["source"] != digest(source)
            or row["unseen"] != c["unseen"]
        ):
            raise ValueError("Changed input")
        row.pop("paths")
        rows.append(row)
        files[name] = digest(path)
        if i % 20 == 0:
            print(i, flush=True)
    dest = out / ("first" if first else "all")
    dest.mkdir(exist_ok=True)
    table = summarize(rows)
    write(dest / "summary.csv", table)
    record_json(
        dest / "done.json", {"source": digest(out / "protocol.json"), "files": files}
    )
    print("complete", len(rows), len(table), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "grade", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
