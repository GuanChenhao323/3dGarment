"""Bound the cost of a correct anonymous graph with and without port compatibility."""

import warnings

import anonymous_cover as flow
import networkx as nx
import numpy as np
from anonymous_pattern import MAX_LIVE
from audit_sewn_order import incidence
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp

from experiments.structure import local_graph_support as support

EPS = 1e-5


def label(key, v):
    return -1 if not v else sum(v) if len(key) == 1 else len(v)


def cheap_options(search, cost):
    rows = []
    for k, start, vocab in zip(
        search.keys, search.offsets[:-1], search.vocab, strict=True
    ):
        row = {}
        for j, v in enumerate(vocab):
            n = label(k, v)
            col = int(start + j)
            if n not in row or cost[col] < cost[row[n]]:
                row[n] = col
        rows.append(row)
    return rows


def histogram(search, rows, cost, graph):
    counts = support.requirements(search.keys, graph)
    if min(counts.values()) < 0:
        return None
    totals = []
    for size in (1, 2):
        labels = [n for (t, n), qty in counts.items() if t == size for _ in range(qty)]
        lookup = [
            row for k, row in zip(search.keys, rows, strict=True) if len(k) == size
        ]
        if len(lookup) != len(labels):
            raise ValueError("Mismatched slot counts")
        if not labels:
            totals.append(0.0)
            continue
        mat = np.array(
            [[cost[row[n]] if n in row else np.inf for n in labels] for row in lookup]
        )
        # One dummy penalty is larger than any complete finite assignment.
        cap = 1 + len(labels) * float(cost.max())
        i, j = linear_sum_assignment(np.where(np.isfinite(mat), mat, cap))
        if not np.isfinite(mat[i, j]).all():
            return None
        totals.append(float(mat[i, j].sum()))
    return totals


def assigned_graph(search, ids):
    g = nx.MultiGraph()
    degrees = {}
    for group, i in enumerate(ids):
        key = search.keys[group]
        n = label(key, search.vocab[group][i - search.offsets[group]])
        if n < 0:
            continue
        if len(key) == 1:
            degrees[key[0]] = n
            g.add_node(key[0])
        else:
            g.add_edges_from([key] * n)
    if dict(g.degree()) != degrees:
        raise ValueError("Flow did not respect panel degrees")
    return g


def solve(search, target, cost, keep, exact):
    # The binding assigns every reference node once and conserves flow
    # from each end of every edge bundle, including self loops.
    binding = flow.bind(search, keep, target, False)
    if binding is None:
        return {"status": "impossible"}
    stop = len(search.lo) if exact else len(search.keys)
    a, lo, hi = binding.stack(search.A[:stop, keep], search.lo[:stop], search.hi[:stop])
    objective = np.zeros(a.shape[1])
    objective[: len(keep)] = cost[keep]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        sol = milp(
            objective,
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(a, lo, hi),
            options={"threads": 1, "node_limit": 2000, "mip_rel_gap": 0.0},
        )
    if sol.status == 2:
        return {"status": "impossible"}
    if sol.status == 1 or "Solution limit reached" in str(sol.message):
        return {"status": "unknown"}
    if not sol.success:
        raise ValueError(sol.message)
    bits = np.rint(sol.x)
    val = a @ bits
    if (
        np.any(val < lo)
        or np.any(val > hi)
        or not np.all((bits == 0) | (bits == 1))
        or abs(bits @ objective - sol.fun) > EPS
        or abs(sol.fun - sol.mip_dual_bound) > EPS
    ):
        raise ValueError("Not a certified integer result")
    ids = np.sort(keep[bits[: len(keep)] == 1])
    if not np.array_equal(search.groups[ids], np.arange(len(search.keys))):
        raise ValueError("Slot mismatch")
    if not nx.is_isomorphic(assigned_graph(search, ids), incidence(target)):
        raise ValueError("Wrong target incidence")
    if exact:
        witness = search.unpack(ids, cost, cost)
        flow.check(witness["actions"], target, "incidence")
    return {
        "status": "optimal",
        "cost": float(cost[ids].sum()),
        "picks": (ids - search.offsets[:-1]).tolist(),
    }


def classify(h, g, f, c, hit):
    if h is None or "impossible" in (g["status"], f["status"]):
        if hit or f["status"] == "optimal":
            raise ValueError("Contradictory exclusion")
        return "impossible"
    if g["status"] != "optimal" or f["status"] != "optimal":
        return "unknown"
    gh, fh = g["cost"], f["cost"]
    if h > gh + EPS or gh > fh + EPS or fh < c - EPS or (hit and fh > c + EPS):
        raise ValueError("Nonmonotone cost hierarchy")
    if hit:
        return "correct"
    if h > c + EPS:
        return "counts"
    if gh > c + EPS:
        return "partners"
    return "ports" if fh > c + EPS else "tied"


def compare_cost(search, target, cost, incumbent, hit):
    graph = incidence(target)
    if (
        not 0 < graph.number_of_edges() <= MAX_LIVE
        or not np.isfinite(cost).all()
        or min(cost) < 0
    ):
        raise ValueError("Unsupported cost or live count")
    rows = cheap_options(search, cost)
    h = histogram(search, rows, cost, graph)
    if h is None:
        if hit:
            raise ValueError("Infeasible incumbent")
        return {"reason": "impossible"}
    keep = np.array(sorted(c for r in rows for c in r.values()))
    g = solve(search, target, cost, keep, False)
    f = solve(search, target, cost, search.ind, True)
    reason = classify(sum(h), g, f, incumbent, hit)
    return {"reason": reason, "h": h, "g": g, "f": f, "c": incumbent}
