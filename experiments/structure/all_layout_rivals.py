"""Separate all competing legal layouts from targets under a box of local perturbations."""

import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix, vstack
from score_anonymous_beam import shape

from experiments.structure import source_cover as cover

TOL = 1e-4


def optimize(matrix, cost, keep):
    a, lo, hi = matrix
    c = np.zeros(a.shape[1])
    c[: len(keep)] = cost[keep]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        out = milp(
            c,
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(a, lo, hi),
            options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
        )
    if out.status == 2:
        return None
    if out.status == 1:
        raise TimeoutError("node_limit")
    if not out.success:
        raise ValueError(out.message)
    bits = np.rint(out.x)
    vals = a @ bits
    if not (
        np.all((bits == 0) | (bits == 1))
        and np.all(vals >= lo - 1e-6)
        and np.all(vals <= hi + 1e-6)
        and abs(bits @ c - out.fun) < 1e-6
        and abs(out.fun - out.mip_dual_bound) < 1e-6
    ):
        raise ValueError("Unverified solution")
    return keep[bits[: len(keep)] == 1]


def limit(matrix, weights, bound):
    a, lo, hi = matrix
    row = csr_matrix(np.pad(weights, (0, a.shape[1] - len(weights))).reshape(1, -1))
    return vstack([a, row], format="csc"), np.r_[lo, -np.inf], np.r_[hi, bound]


def favorable(s, cost, ids, radius):
    # Choosing the other option at a differing slot costs 2b extra.
    return cost + 2 * radius * (s.ind != ids[s.groups])


def verify(s, ids, keep, cost):
    if not np.isin(ids, keep).all() or not np.array_equal(
        s.groups[ids], np.arange(len(s.keys))
    ):
        raise ValueError("Wrong menu")
    return s.unpack(ids, cost, cost)


def separate(s, z, keep, base, target, stage, radius, cap=64):
    if (
        stage not in ("incidence", "oriented")
        or radius < 0
        or not 0 < len(target[1]) <= cover.MAX_LIVE
    ):
        raise ValueError("Invalid comparison")
    keep = np.unique(keep)
    cost = s.costs(z)[0]
    legal = (s.A[:, keep], s.lo, s.hi)
    binding = (
        cover.signed(s, keep, target)
        if stage == "oriented"
        else cover.flow.bind(s, keep, target, False)
    )
    verify(s, base, keep, cost)
    result = {"status": "unknown", "rounds": []}
    if binding is None:
        return {**result, "status": "excluded"}
    master = binding.stack(*legal)
    x = base
    try:
        for _ in range(cap):
            # S(y)+2b d(x,y) >= S(x) expressed as an upper bound on adjusted cost.
            delta = 2 * radius * (keep != x[s.groups[keep]])
            master = limit(master, cost[keep] - delta, cost[x].sum() + TOL)
            y = optimize(master, cost, keep)
            if y is None:
                return {**result, "status": "excluded"}
            plan = verify(s, y, keep, cost)
            if not cover.match(shape(plan["actions"]), target)[stage]:
                raise ValueError("Bad candidate")
            w = favorable(s, cost, y, radius)
            alt = limit(legal, np.isin(keep, y).astype(float), len(y) - 1)
            x = optimize(alt, w, keep)
            step = {"candidate": plan["picks"]}
            result["rounds"].append(step)
            if x is None:
                return {**result, "status": "strict"}
            step["rival"] = verify(s, x, keep, cost)["picks"]
            margin = float(w[x].sum() - w[y].sum())
            check = z[y].sum() - z[x].sum() + 2 * radius * np.sum(y != x)
            if abs(margin - check) > 1e-6 or np.array_equal(x, y):
                raise ValueError("Wrong competitor margin")
            step["margin_micro"] = round(margin * 1e6)
            if margin > TOL:
                return {**result, "status": "strict"}
            if margin >= -TOL - 1e-6:
                return {**result, "reason": "tie"}
        return {**result, "reason": "round_limit"}
    except TimeoutError:
        return {**result, "reason": "node_limit"}
