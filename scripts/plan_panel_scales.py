"""Size anonymous panels without using the evaluation labels or match status."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
from assignment_ease import (
    DIAGONALS,
    Line,
    SolverConfig,
    compact,
    domain,
    expand,
    failures,
    free_edges,
    linprog,
    matrix,
    minimum_motion,
    parse_output,
    slopes,
    support,
    tolerance,
)
from repeat_assignment_grade import (
    DRAW,
    SEEDS,
    archive,
    checked,
    digest,
    private,
    read,
    signature,
)

PLAN = Path("docs/panel-scale-plan.md")
ARMS = ("lookahead", "immediate")


def reach(panel):
    c = panel.vertices.mean(axis=0)
    return float(
        max(
            np.max(np.abs((e.pts[0] - c) @ DIAGONALS.T + support(e)))
            for e in panel.edges
        )
    )


def choose(p, ops, budget=None):
    """Allow virtual moves only when computing the lookahead solution."""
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
    limits.append((0.0, 9.99 if budget is None else 0.0))
    extent = {k: reach(v) for k, v in sorted(p.panels.items())}
    scale, amount = {}, {}
    for k, d in extent.items():
        cap = min(0.10, 10 / max(d, 1e-7))
        scale[k] = len(limits)
        amount[k] = len(limits) + 1
        limits.extend([(-cap, cap), (0, 10)])
    rows = []
    rhs = []
    equations = []

    def limit(row, val=0.0):
        rows.append(row)
        rhs.append(val)

    def shift(i, axis, weight):
        j = 2 * i + axis
        return [(j, weight), (j + n, -weight)]

    for k, d in extent.items():
        for sign in (1.0, -1.0):
            limit([(scale[k], sign * d), (amount[k], -1.0)])
    if budget is not None:
        limit([(i, 1.0) for i in amount.values()], budget + 1e-6)

    def protect(name, row, length):
        # Preserve short edges and both lower bounds of domain after scaling.
        t = scale[name]
        floor = SolverConfig().min_edge_mm + 1e-5
        if length < floor:
            limit([(t, -1.0)])
            limit(row)
        else:
            limit([(t, -length)], length - floor)
            limit(row + [(t, -0.95 * length)], 0.95 * length)
            limit(row + [(t, -length)], length - floor)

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
            protect(name, row, length)
            continue
        col = delta[k]
        if limits[col][1] is None:
            limits[col] = (None, None)
            protect(name, [(col, -1.0)], length)
        else:
            limit([(scale[name], -1.0)])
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
    slack = []
    for op in ops:
        a, b = map(tuple, op[1:3])
        lo, hi = slopes(op)
        threshold = tolerance(op, "reserve")
        extra = []
        if budget is None:
            threshold -= 0.01
        else:
            slack.append(len(limits))
            extra = [(len(limits), -1.0)]
            limits.append((0.0, None))
        for x, y in ((lo, -1.0), (-hi, 1.0)):
            limit(
                [
                    (delta[a], x),
                    (delta[b], y),
                    (scale[a[0]], x * edges[a].length()),
                    (scale[b[0]], y * edges[b].length()),
                ]
                + extra,
                threshold - x * edges[a].length() - y * edges[b].length(),
            )

    size = len(limits)
    cost = np.zeros(size)
    cost[list(amount.values()) if budget is None else slack] = 1.0
    result = linprog(
        cost,
        A_ub=matrix(rows, size),
        b_ub=rhs,
        A_eq=matrix(equations, size),
        b_eq=np.zeros(len(equations)),
        bounds=limits,
        method="highs-ds",
    )
    if result.status == 2 and budget is None:
        return None
    if not result.success:
        raise RuntimeError(result.message)
    t = {k: float(result.x[j]) for k, j in scale.items()}
    movement = [abs(v) * extent[k] for k, v in t.items()]
    if max(movement) > 10.00001 or (
        budget is not None and sum(movement) > budget + 1e-5
    ):
        raise ValueError("Movement")
    return {"delta": t, "sum": sum(movement), "peak": max(movement)}


def resize(obj, delta):
    z = deepcopy(obj)
    for d in z["panels"]:
        t = delta[d["name"]]
        if not abs(t) <= 0.100001:
            raise ValueError("Scale")
        if not t:
            continue
        v = np.asarray(d["verts"], dtype=float)
        d["verts"] = (v + t * (v - v.mean(axis=0))).tolist()
        for e in d["edges"]:
            count = {"line": 0, "quad": 1, "cubic": 2, "arc": 1}[e[0]]
            for i in range(1, count + 1):
                e[i] = (np.asarray(e[i]) * (1 + t)).tolist()
    return z


def propose(obj, p, ops, candidate):
    delta = candidate["delta"]
    z = resize(obj, delta)
    try:
        q = parse_output(compact(z), "geometry")[0]
    except ValueError:
        return {**candidate, "status": "parse"}
    for k, panel in p.panels.items():
        for a, b in zip(panel.edges, q.panels[k].edges, strict=True):
            if (
                type(a) is not type(b)
                or abs(a.length() * (1 + delta[k]) - b.length()) > 1e-5
            ):
                return {**candidate, "status": "geometry"}
    if failures(q) - failures(p):
        return {**candidate, "status": "cut"}
    r, sol = minimum_motion(q, ops, "reserve")
    return {
        **candidate,
        "status": "ok",
        "geometry": z,
        "radius": r,
        "reachable": int(sol is not None),
    }


def plan(item):
    d = item["drawing"]
    if d["status"] != "ok":
        return {"gate": "invalid"}
    obj = d["geometry"]
    p = parse_output(compact(obj), "geometry")[0]
    ops = expand(obj, item["rules"]["original"])
    r, sol = minimum_motion(p, ops, "reserve")
    if sol is not None:
        return {"gate": "already", "radius": r}
    first = choose(p, ops)
    if first is None:
        return {"gate": "outside", "radius": r}
    other = choose(p, ops, first["sum"])
    return {
        "gate": "candidate",
        "radius": r,
        **{
            a: propose(obj, p, ops, v)
            for a, v in zip(ARMS, (first, other), strict=True)
        },
    }


def run(root, first, replay):
    private(root)
    src = root / "assignment_repeat"
    idx = read(src / "all.json")
    if digest(src / "all.json") != DRAW or idx["source"] != digest(
        src / "protocol.json"
    ):
        raise ValueError("Generation")
    schedule = read(src / "protocol.json")["schedule"]
    stamp = {
        "code": digest(Path(__file__)),
        "plan": digest(PLAN),
        "draw": DRAW,
        "helpers": signature(
            (
                "assignment_ease",
                "repeat_assignment_grade",
                "repeat_assignment_draw",
                "free_boundary_lengths",
                "minimum_seam_radius",
                "shared_lengths",
                "guard_cut_geometry",
                "score_stitch_program",
            )
        ),
    }

    def one(i):
        d = checked(src, idx["files"], i)
        return {
            "input": idx["files"][f"case_{i:03d}.json"],
            "runs": {s: plan(d["runs"][s]) for s in SEEDS},
        }

    out = root / "panel_scales"
    archive(out, stamp, schedule, one, first, replay)
    from collections import Counter

    print(
        Counter(
            v["gate"]
            for i in (schedule[:8] if first else schedule)
            for v in read(out / f"case_{i:03d}.json")["runs"].values()
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for k in ("first", "replay"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
