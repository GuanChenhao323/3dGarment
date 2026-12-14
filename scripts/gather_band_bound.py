"""Certify exclusions for a whole interval of gather ratios, with shared endpoints."""

import math

import numpy as np
from scipy.optimize import linprog
from score_coupled_images import displacement
from seam_reach import locked
from shared_endpoint_bound import lower, model, worst
from solve_local_seam_graph import solve_local


def widen(problem, ops, bands):
    """Relax lo <= D/R <= hi by imposing D/hi - R <= t and R - D/lo <= t."""
    old, b, E, f, domain, masses = problem
    A = old.copy()
    box = domain.copy()
    box[0, 1] = 2 * max(box[:, 1]) + 1
    rows = np.flatnonzero(old[:, 0].toarray().ravel() == -1)
    if len(rows) != 2 * len(ops) or set(bands) != {
        j for j, x in enumerate(ops) if x[0] == "gather"
    }:
        raise ValueError("Bad band coverage")
    for j, (lo, hi) in bands.items():
        r = ops[j][3]
        if (
            not 1.1 <= lo <= hi <= math.inf
            or not math.isfinite(lo)
            or not 1 < r < math.inf
        ):
            raise ValueError("Bad gather band")
        for sign, i, ratio in ((1, rows[2 * j], hi), (-1, rows[2 * j + 1], lo)):
            row = old.getrow(i)
            donor = [
                h
                for h, d in zip(row.indices, row.data, strict=True)
                if h and d == sign / r
            ]
            if (
                len(donor) != 1
                or row.nnz != 3
                or not any(
                    h and d == -sign for h, d in zip(row.indices, row.data, strict=True)
                )
                or b[i] != 0
            ):
                raise ValueError("Wrong donor row")
            if sign == 1:
                col = donor[0]
            elif col != donor[0]:
                raise ValueError("Different donors")
            A[i, col] = sign / ratio
    return A, b, E, f, box, masses


def certificate(problem):
    A, b, E, f, domain, _ = problem
    cost = np.zeros(len(domain))
    cost[0] = 1
    sol = linprog(cost, A, b, E, f, bounds=domain, method="highs-ds")
    if not sol.success:
        return {"status": "unknown", "code": int(sol.status)}
    proof = {
        key: [[i, float(v)] for i, v in enumerate(vals) if v]
        for key, vals in (
            ("le", np.minimum(0, sol.ineqlin.marginals)),
            ("eq", sol.eqlin.marginals),
        )
    }
    lb = lower(problem, proof)
    if lb > 3.00001:
        return {"status": "excluded", "bound": lb, "dual": proof}
    return {"status": "unknown", "bound": lb}


def witness(p, ops):
    from shared_endpoint_bound import diagnose

    q = solve_local(p, ops)
    if worst(q, ops) > 3:
        result = diagnose(p, ops)
        if result["status"] not in ("initial", "witness"):
            return None
        q = p.copy()
        for name, i, delta in result.get("moves", []):
            q.panels[name].vertices[i] += delta
        for panel in q.panels.values():
            panel.sync_edges()
    if (
        displacement(p, q) > 10.000001
        or worst(q, ops) > 3
        or any(
            not np.array_equal(q.panels[k].vertices[i], p.panels[k].vertices[i])
            for k, i in locked(p)
        )
    ):
        raise ValueError("Invalid nonlinear witness")
    return {
        "worst": worst(q, ops),
        "vertices": {k: v.vertices.tolist() for k, v in q.panels.items()},
    }


def sweep(p, ops, semantic):
    base = model(p, ops)

    def constant(lo, hi):
        return {j: (lo, hi) for j in semantic}

    def test(intervals):
        return certificate(widen(base, ops, intervals))

    reference = test({j: (ops[j][3], ops[j][3]) for j in semantic})
    safe = test(semantic)
    free = test(constant(1.1, math.inf))
    results = []
    for idx in range(22, 61):
        a = idx / 20
        b = (idx + 1) / 20 if idx < 60 else math.inf
        cert = test(constant(a, b))
        r = a + 0.025 if idx < 60 else a
        sample = [[*s[:3], r] if i in semantic else s for i, s in enumerate(ops)]
        seen = None if cert["status"] == "excluded" else witness(p, sample)
        results.append(
            {
                "lo": a,
                "hi": b if idx < 60 else None,
                "certificate": cert,
                "probe": r,
                "witness": seen,
            }
        )
    return {"reference": reference, "semantic": safe, "free": free, "grid": results}
