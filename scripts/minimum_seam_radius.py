"""Independent minimum-radius test for fixed-direction drawings with full references."""

import argparse
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read, record_json
from replay_t2_sources import read_inputs
from scipy.optimize import linprog
from score_stitch_program import parse_output
from seam_fragments import signature
from seam_reach import floor_error, min_chord
from shared_lengths import DIAGONALS, materialize, support
from solve_local_seam_graph import residual
from solve_shared_lengths import control, groups
from summarize_visual_mates import write

from sewable.core.geometry import Arc
from sewable.gen.stitch_program import compact
from sewable.solver import SolverConfig


def domain(e):
    l = e.length()
    if l <= 1e-7 or (isinstance(e, Arc) and e.radius <= e.chord() / 2 + 1e-6):
        return 0.0, 0.0
    return min(0.0, max(-0.95 * l, SolverConfig().min_edge_mm + 1e-5 - l)), None


def individual(e, radius):
    length = e.length()
    d = e.pts[-1] - e.pts[0]
    c = np.linalg.norm(d)
    r = 2 * radius
    # This first interval permits rotations and ignores motion inside curves.
    moving = (
        (0.0, float("inf"))
        if c < 1e-9
        else (
            length * min_chord(d, r) / c,
            length * np.hypot(max(abs(d)) + r, min(abs(d))) / c,
        )
    )
    if domain(e)[1] == 0:
        return moving, (length, length)
    lo, hi = support(e)
    span = float(max(hi - lo))
    change = length * r / span
    return moving, (length + max(domain(e)[0], -change), length + change)


def isolated(p, ops, radius=10.0):
    blocks = [[], []]
    for j, op in enumerate(ops):
        a, b = [individual(p.edge(tuple(k)), radius) for k in op[1:3]]
        for i in range(2):
            if floor_error(op, a[i], b[i]) > 3.000001:
                blocks[i].append(j)
    if not set(blocks[0]) <= set(blocks[1]):
        raise ValueError("Inconsistent interval bounds")
    return blocks


def minimum(p, ops):
    # Variables: maximum motion, two diagonal shifts per panel origin,
    # and one length delta per edge. All other vertices follow by integration.
    names = sorted(p.panels)
    index = {(n, j): None for n in names for j in range(len(p.panels[n].edges))}
    index = {k: i + 1 + 2 * len(names) for i, k in enumerate(index)}
    size = 1 + 2 * len(names) + len(index)
    bounds = (
        [(0, None)]
        + [(None, None)] * (2 * len(names))
        + [domain(p.edge(k)) for k in index]
    )
    rows = []
    rhs = []
    closure = []
    lengths = {k: p.edge(k).length() for k in index}

    def constrain(row, b):
        rows.append(row)
        rhs.append(b)

    for j, name in enumerate(names):
        panel = p.panels[name]
        if not panel.is_loop():
            raise ValueError("Open panel")
        origin = np.zeros((2, size))
        origin[0, 1 + 2 * j] = origin[1, 2 + 2 * j] = 1.0
        cur = origin.copy()
        for i, e in enumerate(panel.edges):
            k = (name, i)
            col = index[k]
            length = lengths[k]
            inv = 1 / length if length > 1e-7 else 0.0
            # Only mu = u*x + v*y at the diagonal extremes is needed.
            for corner in support(e):
                for a in range(2):
                    row = cur[a].copy()
                    row[col] += corner[a] * inv
                    for sign in (1.0, -1.0):
                        v = sign * row
                        v[0] = -1.0
                        constrain(v, 0.0)
            cur[:, col] = DIAGONALS @ (e.pts[-1] - e.pts[0]) * inv
        closure.extend(cur - origin)
    for op in ops:
        a, b = map(tuple, op[1:3])
        if op[0] == "seam_equal":
            lower = upper = 1.0
        elif op[0] == "ease":
            lower, upper = 1 / (1 + op[3]), 1.0
        elif op[0] == "gather":
            lower = upper = 1 / op[3]
        else:
            raise ValueError("Unknown relation")
        for x, y in ((lower, -1.0), (-upper, 1.0)):
            row = np.zeros(size)
            row[index[a]] = x
            row[index[b]] = y
            constrain(row, 3.0 - x * lengths[a] - y * lengths[b])
    cost = np.zeros(size)
    cost[0] = 1.0
    res = linprog(
        cost,
        A_ub=rows,
        b_ub=rhs,
        A_eq=closure,
        b_eq=np.zeros(len(closure)),
        bounds=bounds,
        method="highs-ds",
    )
    if res.status == 2:
        return None, None
    if not res.success:
        raise RuntimeError(res.message)
    z = res.x
    solution = {}
    for j, name in enumerate(names):
        panel = p.panels[name]
        v = np.zeros_like(panel.vertices)
        dl = [float(z[index[name, i]]) for i in range(len(panel.edges))]
        cur = DIAGONALS.T @ z[1 + 2 * j : 3 + 2 * j] * 0.5
        touched = set()
        for i, (s, t) in enumerate(panel.endpoints):
            if s in touched:
                raise ValueError("Repeated vertex")
            touched.add(s)
            v[s] = cur
            length = lengths[name, i]
            if length > 1e-7:
                cur = cur + (panel.vertices[t] - panel.vertices[s]) * (dl[i] / length)
        if len(touched) != len(v):
            raise ValueError("Unused vertices")
        solution[name] = {"shift": v.tolist(), "length": dl}
    q = materialize(p, solution, budget=float(z[0]))
    if any(residual(q, op) > 3.00001 for op in ops):
        raise ValueError("Invalid optimum")
    return float(z[0]), solution


FIELDS = (
    "valid",
    "complete",
    "exact_complete",
    "mobile",
    "isolated",
    "joint",
    "within_20",
    "within_50",
    "infeasible",
    "directed",
    "cut_directed",
    "missed",
    "unseen_exact_joint",
)


def run(pred, grade, solved, out, first):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    tables, n = read_inputs("serial", pred, grade, first)
    meta = read(solved / "protocol.json")
    seal = read(solved / ("first" if first else "all") / "done.json")
    if (
        meta["source"] != digest(pred / "protocol.json")
        or meta["grade"] != digest(grade / "protocol.json")
        or meta["code"] != digest(Path(__file__).with_name("solve_shared_lengths.py"))
        or meta["helpers"] != signature(meta["helpers"])
        or meta["geometry"] != digest(Path("sewable/core/geometry.py"))
        or seal["source"] != digest(solved / "protocol.json")
        or len(seal["files"]) != n
    ):
        raise ValueError("Changed sources")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "source": seal["source"],
            "helpers": signature(
                ("shared_lengths", "seam_reach", "solve_shared_lengths")
            ),
        },
    )
    rows = []
    for i, (d, _) in enumerate(tables["program"][:n], 1):
        name = f"case_{i:03d}.json"
        rec = read(solved / name)
        if (
            rec["source"] != digest(grade / name)
            or rec["rank"] != i
            or seal["files"][name] != digest(solved / name)
        ):
            raise ValueError("Broken source")
        prev = rec["declared"]
        row = dict(rank=i, unseen=rec["unseen"], **dict.fromkeys(FIELDS, 0))
        row["valid"] = int(d["status"] == "ok")
        if prev["valid"] != row["valid"]:
            raise ValueError("Missing reference solution")
        if prev["complete"]:
            path = out / name
            if not path.exists():
                p = parse_output(compact(d["geometry"]), "geometry")[0]
                ops = control(read(grade / name))["oracle"]
                mobile, single = isolated(p, ops)
                r, step = minimum(p, ops)
                record_json(
                    path,
                    {
                        "source": seal["files"][name],
                        "mobile": mobile,
                        "single": single,
                        "radius": r,
                        "solution": step,
                    },
                )
            data = read(path)
            if data["source"] != seal["files"][name]:
                raise ValueError("Changed input")
            r = data["radius"]
            joint = int(r is not None and r <= 10.00001)
            row.update(
                complete=1,
                exact_complete=prev["exact"],
                mobile=int(not data["mobile"]),
                isolated=int(not data["single"]),
                joint=joint,
                within_20=int(r is not None and r <= 20.00001),
                within_50=int(r is not None and r <= 50.00001),
                infeasible=int(r is None),
                directed=prev["directed"],
                cut_directed=prev["cut_directed"],
                missed=joint - prev["directed"],
                unseen_exact_joint=joint * prev["exact"] * row["unseen"],
            )
            if not prev["directed"] <= joint <= row["isolated"] <= row["mobile"]:
                raise ValueError("Non-nested witnesses")
        rows.append(row)
    totals = [
        dict(support=tag, n=len(g), **{k: sum(r[k] for r in g) for k in FIELDS})
        for tag, g in groups(rows)
    ]
    write(out / ("first.csv" if first else "all.csv"), totals)
    print("complete", len(rows), len(totals), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("pred", "grade", "solved", "out"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
