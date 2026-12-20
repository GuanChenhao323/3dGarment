"""Compare internal seam targets and displacement caps on sealed complete outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from free_boundary_lengths import (
    TARGET,
    SolverConfig,
    _degenerate_edges,
    failures,
    optimize,
    residual,
    restore,
)
from predict_stitch_program import read, record_json
from report_assignment_prior import ARMS, LEVELS, load_rows, save
from score_stitch_program import parse_output
from transfer_assignment_prior import eligible
from verify_occupancy import (
    POLICIES,
    as_trace,
    cohort,
    contour_key,
    digest,
    expand,
    expected,
    initial,
    inputs,
    mapping_of,
    reference,
    signature,
    structure,
    verifier,
)

from sewable.eval.metrics import match_panels
from sewable.gen.stitch_program import compact

PLAN = Path("docs/assignment-motion.md")
SOURCE = "4c87b4519cbe6f709d076d575ee92e02a58bf26421bda0ac4b54e02abfe1f7ad"
METHODS = ("previous", "boundary", "capped")
FIELDS = (
    "full_rule",
    "self_pass",
    "self_bad",
    "t2",
    "t1_fail",
    "cut_directed",
    "stable_cut",
    "post_complete",
    "lost",
    "reassigned",
    "verified",
    "joint",
    "peak_um",
    "panel_changed",
)


def cap(minimum):
    return min(10.0, minimum + 0.1) if minimum is not None else 10.0


def step(p, ops, budget):
    before = np.array([residual(p, op) for op in ops])
    if np.all(before <= 3):
        return {"solution": None, "factor": 0.0}
    solution = optimize(p, ops, turn=True, interior=False, budget=budget)
    old = failures(p)
    for scale in (1.0, 0.5, 0.25, 0.125):
        q = restore(p, solution, scale)
        after = np.array([residual(q, op) for op in ops])
        if np.any((before <= 3) & (after > 3)):
            continue
        if (
            np.maximum(after - TARGET, 0).sum()
            >= np.maximum(before - TARGET, 0).sum() - 1e-7
        ):
            continue
        if _degenerate_edges(q, SolverConfig().min_edge_mm, p) or failures(q) - old:
            continue
        return {"solution": solution, "factor": scale}
    return {"solution": solution, "factor": 0.0}


def solve(item):
    obj = item["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    data = {}
    for k in POLICIES:
        ops = sorted(expand(obj, item["rules"][k]), key=lambda op: pair(*op[1:3]))
        hard = optimize(p, ops, turn=True, hard=True)
        minimum = None if hard is None else float(hard["radius"])
        budget = cap(minimum)
        a = step(p, ops, 10.0)
        b = step(p, ops, budget) if budget < 10 else a
        data[k] = {
            "minimum": minimum,
            "budget": budget,
            "boundary": {"status": "ok", "step": a},
            "capped": {"status": "ok", "step": b},
        }
    return data


def score(item, prior, solutions, ref):
    d = item["drawing"]
    truth = reference(ref)
    target = expected(*truth)
    obj = d["geometry"]
    exact = int(
        contour_key(*structure(obj))
        == contour_key(*structure(json.loads(ref["geometry_text"])))
    )
    base, tr, p = initial(d, *truth, None)
    if not base["complete"]:
        raise ValueError("Lost input")
    trace = as_trace(tr)
    proof = {"initial": tr, "final": {}}
    check = verifier(
        p,
        mapping_of(p, ref, trace),
        trace,
        base,
        failures(p),
        exact,
        {},
        proof,
        target,
        obj,
    )

    def links(q):
        return {a: b for a, b, _ in match_panels(q, truth[0])["pairs"]}

    old = links(p)
    changed = {}
    result = {}
    raw = check({"status": "ok", "step": {"solution": {}, "factor": 0.0}}, None, "raw")
    if raw != prior["raw"]:
        raise ValueError("Wrong initial geometry")
    for k in POLICIES:
        ops = expand(obj, item["rules"][k])
        z = {}
        for method in METHODS:
            sol = item["solutions"][k] if method == "previous" else solutions[k][method]
            v = check(sol, ops, k + "_" + method)
            if method == "previous" and v != prior[k]:
                raise ValueError("Wrong old score")
            key = compact(sol)
            if key not in changed:
                q = restore(p, **sol["step"])
                changed[key] = int(old != links(q))
            z[method] = {**v, "panel_changed": changed[key]}
        result[k] = z
    return {"scores": result, "proof": proof}


def tables(group, records):
    rows = []
    for a in ARMS:
        for k in LEVELS:
            selected = [
                records[r["rank"], r["runs"][a], k]
                for r in group
                if (r["rank"], r["runs"][a], k) in records
            ]
            for f in POLICIES:
                for method in METHODS:
                    z = [v[f][method] for v in selected]
                    rows.append(
                        {
                            "plan": a,
                            "decoder": k,
                            "policy": f,
                            "solver": method,
                            "n": len(group),
                            "complete": len(z),
                            **{m: sum(v[m] for v in z) for m in FIELDS},
                        }
                    )
    detail = []
    for f in POLICIES:
        for method in METHODS:
            z = [v[f][method] for v in records.values()]
            detail.append(
                {
                    "policy": f,
                    "solver": method,
                    "drawings": len(z),
                    **{m: sum(v[m] for v in z) for m in FIELDS},
                }
            )
    return {"motionstudy_counts.csv": rows, "motionstudy_distinct.csv": detail}


def run(root, paired, refs, first, published):
    group = [r for r in load_rows(root) if r["unseen"]]
    folder = root / "assignment_transfer"
    m, _ = inputs(root / "assignment_grade", "all", "grade_assignment_prior")
    if not (
        len(group) == 111
        and digest(folder / "all.json") == SOURCE
        and m["paired"] == digest(paired / "paired.json")
        and m["refs"] == digest(refs)
    ):
        raise ValueError("Inputs")
    files = read(folder / "all.json")["files"]

    def get(prefix, idx):
        i, j, k = idx
        p = folder / f"{prefix}_{i:03d}_{j}_{k}.json"
        if digest(p) != files[p.name]:
            raise ValueError("Unsealed row")
        return read(p)

    keep = [r for r in group if eligible(r)]
    todo = [
        (r["rank"], j, k) for r in (keep[:2] if first else keep) for j, k in eligible(r)
    ]
    if len(todo) != (8 if first else 24):
        raise ValueError("Schedule")
    out = root / "assignment_motion"
    out.mkdir(exist_ok=True)
    meta = {
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "source": SOURCE,
        "helpers": signature(
            (
                "verify_occupancy",
                "grade_neutral_joint",
                "grade_forest_programs",
                "transfer_assignment_prior",
                "free_boundary_lengths",
                "grade_stitch_vertex",
                "score_stitch_vertex",
                "run_free_boundary",
                "score_rule_recovery",
                "score_stitch_program",
                "shared_lengths",
                "guard_cut_geometry",
                "report_assignment_prior",
                "compare_visible_repairs",
            )
        ),
        "checker": digest(Path("sewable/eval/metrics.py")),
    }

    def store(p, x):
        if published:
            if read(p) != x:
                raise ValueError("Replay drift")
        else:
            record_json(p, x)

    store(out / "protocol.json", meta)
    h = digest(out / "protocol.json")
    saved = {}
    for idx in todo:
        i, j, k = idx
        data = get("solve", idx)
        if data["id"] != list(idx):
            raise ValueError("Different plan")
        f = out / f"solve_{i:03d}_{j}_{k}.json"
        if not published:
            record_json(f, {"source": h, "solutions": solve(data["item"])})
        saved[f.name] = digest(f)
    truth = cohort(paired, refs)
    results = {}
    for idx in todo:
        i, j, k = idx
        f = out / f"solve_{i:03d}_{j}_{k}.json"
        z = read(f)
        if z["source"] != h:
            raise ValueError("Stale solve")
        v = score(
            get("solve", idx)["item"],
            get("score", idx)["scores"],
            z["solutions"],
            truth[i - 1],
        )
        g = out / f"score_{i:03d}_{j}_{k}.json"
        store(g, json.loads(compact({"source": h, "input": saved[f.name], **v})))
        saved[g.name] = digest(g)
        results[idx] = v["scores"]
    if not first and any(
        saved[k] != v for k, v in read(out / "first.json")["files"].items()
    ):
        raise ValueError("Changed pilot")
    dest = out / ("first.json" if first else "all.json")
    store(dest, {"source": h, "files": saved})
    print(len(results), digest(dest))
    if not first:
        save(root / "assignment_grade/all", tables(group, results), published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    opts = p.add_mutually_exclusive_group()
    for k in ("first", "published"):
        opts.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
