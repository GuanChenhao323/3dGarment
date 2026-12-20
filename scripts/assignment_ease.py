"""Allocate motion lexicographically with a tighter internal allowance on predicted ease."""

import argparse
import json
from pathlib import Path

import numpy as np
from compare_visible_repairs import pair
from free_boundary_lengths import (
    DIAGONALS,
    Line,
    SolverConfig,
    _degenerate_edges,
    domain,
    failures,
    free_edges,
    linprog,
    matrix,
    optimize,
    residual,
    restore,
    slopes,
    support,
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

PLAN = Path("docs/assignment-ease.md")
SOURCE = "4c87b4519cbe6f709d076d575ee92e02a58bf26421bda0ac4b54e02abfe1f7ad"
METHODS = ("previous", "plain", "reserve")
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
    "fallback",
)


def tolerance(op, mode):
    if mode == "replay":
        return 3.0
    if mode not in ("plain", "reserve"):
        raise ValueError("Unknown policy")
    return 0.99 if mode == "reserve" and op[0] == "ease" else 2.99


def minimum_motion(p, ops, mode):
    # Same edge domains and displacement bounds as free_boundary_lengths.optimize.
    # The original solver is frozen for replay of earlier outputs.
    turn = True
    free = free_edges(p)
    vertices = {}
    edges = {}
    for name, panel in sorted(p.panels.items()):
        if not panel.is_loop():
            raise ValueError("Open contour")
        for i in range(len(panel.vertices)):
            vertices[name, i] = len(vertices)
        for i, edge in enumerate(panel.edges):
            edges[name, i] = edge
    if any(tuple(k) in free for op in ops for k in op[1:3]):
        raise ValueError("Free edge cannot carry a rule")
    # Split vertex motions into positive and negative parts along each Cartesian axis.
    n = 2 * len(vertices)
    limits = [(0.0, None)] * (2 * n)
    delta = {}
    for k, e in edges.items():
        if k not in free:
            delta[k] = len(limits)
            limits.append(domain(e))
    radius = len(limits)
    limits.append((0.0, None))
    rows = []
    rhs = []
    equations = []

    def limit(row, val=0.0):
        rows.append(row)
        rhs.append(val)

    def shift(i, axis, weight):
        j = 2 * i + axis
        return [(j, weight), (j + n, -weight)]

    for i in vertices.values():
        j = 2 * i
        limit([(j, 1.0), (j + 1, 1.0), (j + n, 1.0), (j + n + 1, 1.0), (radius, -1.0)])
    for k, e in edges.items():
        name, j = k
        a, b = [vertices[name, i] for i in p.panels[name].endpoints[j]]
        length = e.length()
        chord = e.pts[-1] - e.pts[0]
        if k in free:
            # The signed projection is a lower bound on the new straight edge length.
            row = []
            for axis, w in enumerate(chord / length):
                row.extend(shift(a, axis, w) + shift(b, axis, -w))
            limit(row, -domain(e)[0])
            continue
        col = delta[k]
        inv = 1.0 / length if length > 1e-7 else 0.0
        for axis in range(2):
            equations.append(
                shift(b, axis, 1.0) + shift(a, axis, -1.0) + [(col, -chord[axis] * inv)]
            )
        if isinstance(e, Line) or limits[col][1] == 0:
            continue
        for corner in support(e):
            for u, c in zip(DIAGONALS, corner, strict=True):
                r = shift(a, 0, u[0]) + shift(a, 1, u[1]) + [(col, c * inv)]
                for sign in (1.0, -1.0):
                    limit(
                        [(index, sign * value) for index, value in r] + [(radius, -1.0)]
                    )
    for op in ops:
        a, b = map(tuple, op[1:3])
        lo, hi = slopes(op)
        threshold = tolerance(op, mode)
        for x, y in ((lo, -1.0), (-hi, 1.0)):
            limit(
                [(delta[a], x), (delta[b], y)],
                threshold - x * edges[a].length() - y * edges[b].length(),
            )
    size = len(limits)
    cost = np.zeros(size)
    cost[radius] = 1.0
    problem = {
        "A_ub": matrix(rows, size),
        "b_ub": rhs,
        "A_eq": matrix(equations, size),
        "b_eq": np.zeros(len(equations)),
        "bounds": limits,
        "method": "highs-ds",
    }
    result = linprog(cost, **problem)
    if result.status == 2:
        return None, None
    if not result.success:
        raise RuntimeError(result.message)
    minimum = float(result.fun)
    if mode == "replay" or minimum > 10:
        return minimum, None
    limits[radius] = (0.0, min(10.0, minimum + 0.00001))
    cost[radius] = 0.0
    cost[: 2 * n] = 1.0
    other = linprog(cost, **problem)
    if not other.success:
        raise RuntimeError(other.message)
    x = other.x
    move = (x[:n] - x[n : 2 * n]).reshape(-1, 2)
    panels = {}
    for name, panel in p.panels.items():
        panels[name] = {
            "shift": [
                move[vertices[name, i]].tolist() for i in range(len(panel.vertices))
            ],
            "length": [
                None if (name, i) in free else float(x[delta[name, i]])
                for i in range(len(panel.edges))
            ],
        }
    return minimum, {"turn": turn, "radius": float(x[radius]), "panels": panels}


def propose(p, ops, k, previous):
    radius, solution = minimum_motion(p, ops, k)
    if solution is None:
        return previous, "infeasible", radius
    q = restore(p, solution)
    if any(residual(q, op) > tolerance(op, k) + 1e-5 for op in ops):
        return previous, "tolerance", radius
    if _degenerate_edges(q, SolverConfig().min_edge_mm, p) or failures(q) - failures(p):
        return previous, "cut", radius
    return {"status": "ok", "step": {"solution": solution, "factor": 1.0}}, "", radius


def solve(item):
    obj = item["drawing"]["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    data = {}
    for k in POLICIES:
        ops = sorted(expand(obj, item["rules"][k]), key=lambda op: pair(*op[1:3]))
        value = minimum_motion(p, ops, "replay")
        r = value[0]
        prior = optimize(p, ops, turn=True, hard=True)
        if (
            (r is None) != (prior is None)
            or r is not None
            and abs(r - prior["radius"]) > 1e-5
        ):
            raise ValueError("Different hard problem")
        data[k] = {"fallback": {"previous": ""}, "radii": {}}
        for method in METHODS[1:]:
            s, why, radius = propose(p, ops, method, item["solutions"][k])
            data[k][method] = s
            data[k]["fallback"][method] = why
            data[k]["radii"][method] = radius
        if (
            not any(op[0] == "ease" for op in ops)
            and data[k]["plain"] != data[k]["reserve"]
        ):
            raise ValueError("Different result without ease")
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
            z[method] = {
                **v,
                "panel_changed": changed[key],
                "fallback": int(bool(solutions[k]["fallback"][method])),
            }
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
    return {"easemotion_counts.csv": rows, "easemotion_distinct.csv": detail}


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
    out = root / "assignment_ease"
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
