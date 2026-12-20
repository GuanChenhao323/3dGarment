"""Simultaneous endpoint bounds and repeated linearization within the original L1 balls."""

import json
from itertools import product

import numpy as np
from scipy.optimize import linprog
from seam_reach import locked
from shared_endpoint_bound import diagnose, lower, model, worst
from shared_lengths import matrix, slopes
from solve_local_seam_graph import residual, vertices

from sewable.solver import SolverConfig
from sewable.solver.solve import _degenerate_edges

EPS = 1e-6


def offsets(p, q):
    return {
        (k, j): d
        for k, a in p.panels.items()
        for j, d in enumerate(q.panels[k].vertices - a.vertices)
        if np.any(d)
    }


def shifted(p, moves):
    q = p.copy()
    for (k, i), v in moves.items():
        q.panels[k].vertices[i] += v
    for panel in q.panels.values():
        panel.sync_edges()
    return q


def serialize(p, q):
    return [[k, int(i), d.tolist()] for (k, i), d in sorted(offsets(p, q).items())]


def replay(p, rows, budget=10.0):
    moves = {(k, i): np.asarray(d, float) for k, i, d in rows}
    if (
        len(moves) != len(rows)
        or locked(p).intersection(moves)
        or any(
            u.shape != (2,)
            or not np.isfinite(u).all()
            or np.abs(u).sum() > budget + EPS
            or not 0 <= i < len(p.panels[k].vertices)
            for (k, i), u in moves.items()
        )
    ):
        raise ValueError("Invalid movement record")
    return shifted(p, moves)


def valid(p, q):
    return not _degenerate_edges(q, SolverConfig().min_edge_mm, p)


def step(p, q, ops, budget=10.0, trust=None):
    """Variables are signed net displacements from p. Gradients are evaluated at q."""
    free = sorted(
        {k for op in ops for ref in op[1:3] for k in vertices(p, ref)} - locked(p)
    )
    if not free:
        return q
    anchor = offsets(p, q)
    n = 2 * len(free)
    index = {k: 2 * i for i, k in enumerate(free)}
    x = np.concatenate([anchor.get(k, np.zeros(2)) for k in free])
    rows = []
    rhs = []
    for i in index.values():
        rows.append([(i, 1), (i + 1, 1), (i + n, 1), (i + n + 1, 1)])
        rhs.append(budget)
        if trust is not None:
            for a, b in product((-1.0, 1.0), repeat=2):
                rows.append([(i, a), (i + 1, b), (i + n, -a), (i + n + 1, -b)])
                rhs.append(trust + a * x[i] + b * x[i + 1])
    for op in ops:
        terms = []
        for ref in op[1:3]:
            e = q.edge(tuple(ref))
            grad = e.length_grad()
            coefficients = []
            for key, v in zip(vertices(q, ref), (grad[0], grad[-1]), strict=True):
                if key in index:
                    coefficients.extend(
                        (index[key] + j, float(a)) for j, a in enumerate(v)
                    )
            terms.append(
                (e.length() - sum(x[j] * v for j, v in coefficients), coefficients)
            )
        lo, hi = slopes(op)
        for weights in ((lo, -1), (-hi, 1)):
            row = [(2 * n, -1)]
            c = 0.0
            for w, (base, coeff) in zip(weights, terms, strict=True):
                c += w * base
                for j, v in coeff:
                    row.extend([(j, v * w), (j + n, -v * w)])
            rows.append(row)
            rhs.append(-c)
    solution = linprog(
        np.r_[np.full(2 * n, 1e-6), 1.0],
        matrix(rows, 2 * n + 1),
        np.array(rhs),
        bounds=[(0, None)] * (2 * n) + [(2.98, None)],
        method="highs-ds",
    )
    if not solution.success:
        raise ArithmeticError(solution.message)
    y = solution.x[:n] - solution.x[n : 2 * n]
    moves = {k: y[i : i + 2] for k, i in index.items()}
    if any(abs(v).sum() > budget + EPS for v in moves.values()):
        raise ArithmeticError("Cumulative budget exceeded")
    return shifted(p, moves)


def refine(p, ops, seed=None, iterations=18, budget=10.0):
    q = p if seed is None else seed
    initial = worst(q, ops)
    trace = [initial]
    first = None
    trust = None
    for _ in range(iterations):
        if trace[-1] <= 3:
            break
        try:
            trial = step(p, q, ops, budget, trust)
        except ArithmeticError as exc:
            return q, {"error": str(exc), "trace": trace, "first": first}
        value = worst(trial, ops)
        admissible = valid(p, trial)
        if first is None:
            first = {"peak": value, "valid": int(admissible)}
        if admissible and value < trace[-1] - 1e-8:
            q = trial
            trace.append(value)
            trust = budget if trust is None else min(2 * budget, trust * 1.5)
        else:
            trust = budget / 2 if trust is None else trust / 2
            if trust < 0.001:
                break
    return q, {"trace": trace, "first": first}


def checked_bound(p, ops):
    if not ops:
        return {"status": "initial", "error": 0.0}
    proof = json.loads(json.dumps(diagnose(p, ops)))
    if proof["status"] == "joint":
        lb = lower(model(p, ops), proof["dual"])
        if lb <= 3.00001 or abs(lb - proof["bound"]) > 1e-7:
            raise ValueError("Failed dual replay")
    return proof


def witness(p, ops, proof):
    if proof["status"] == "initial":
        return p
    if proof["status"] != "witness":
        return None
    q = replay(p, proof["moves"])
    if worst(q, ops) > 3:
        raise ValueError("Mean motion is not feasible")
    return q if valid(p, q) else None


def conflict(p, ops, proof):
    """Shrink a proven conflict, certifying all exclusions we rely on."""
    all_ids = tuple(range(len(ops)))
    cache = {all_ids: proof}

    def bound(ids):
        ids = tuple(sorted(ids))
        if ids not in cache:
            cache[ids] = checked_bound(p, [ops[i] for i in ids])
        return cache[ids]

    def shrink(base, items):
        if base and bound(base)["status"] == "joint":
            return ()
        if len(items) == 1:
            return items
        mid = len(items) // 2
        a, b = items[:mid], items[mid:]
        left = shrink(base + b, a)
        right = shrink(base + left, b)
        return left + right

    ids = tuple(sorted(shrink((), all_ids)))
    cert = bound(ids)
    if not ids or cert["status"] != "joint":
        raise ValueError("Invalid conflict")
    singles = []
    for i in ids:
        s = bound((i,))
        q = witness(p, [ops[i]], s)
        if q is None and s["status"] != "joint":
            q, _ = refine(p, [ops[i]])
        if q is not None and residual(q, ops[i]) <= 3 and valid(p, q):
            moves = serialize(p, q)
            check = replay(p, json.loads(json.dumps(moves)))
            if residual(check, ops[i]) > 3:
                raise ValueError("Single request replay")
            singles.append({"index": i, "moves": moves})
    movable = [
        {v for ref in ops[i][1:3] for v in vertices(p, ref)} - locked(p) for i in ids
    ]
    repeated = sum(len(t) for t in movable) - len(set().union(*movable))
    status = (
        "single"
        if len(ids) == 1
        else "shared"
        if len(singles) == len(ids)
        else "unattributed"
    )
    if status == "shared" and not repeated:
        raise ValueError("No shared movable vertex")
    return {
        "status": status,
        "ids": list(ids),
        "proof": cert,
        "singles": singles,
        "repeated": repeated,
        "initial_good": sum(int(residual(p, ops[i]) <= 3) for i in ids),
    }
