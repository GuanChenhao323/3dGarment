"""Add separable expected absolute count errors to exact-cover planning."""

import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix, hstack, vstack


def features(search, bins):
    if bins == 2:
        return csc_matrix(
            np.stack(
                [search.classes * search.is_panel, search.classes * (~search.is_panel)]
            )
        )
    degree = np.array(
        [
            sum(v) if len(k) == 1 and v else -1
            for k, opts in zip(search.keys, search.vocab, strict=True)
            for v in opts
        ]
    )
    idx = np.flatnonzero(degree >= 0)
    return csc_matrix(
        (np.ones(len(idx)), (degree[idx], idx)), shape=(bins, len(degree))
    )


def tails(raw, widths):
    raw = np.asarray(raw, dtype=float)
    if (
        raw.shape != (sum(widths),)
        or not np.isfinite(raw).all()
        or raw.min() < 0
        or raw.max() > 1
    ):
        raise ValueError("Invalid probabilities")
    return [np.sort(t)[::-1] for t in np.split(raw, np.cumsum(widths)[:-1])]


def penalty(counts, ps):
    # Sum of expected absolute errors. Unmodelled higher thresholds have zero tail.
    return sum(
        float(k + p.sum() - 2 * p[: int(k)].sum())
        for k, p in zip(counts, ps, strict=True)
    )


def optimize(s, costs, base, matrix, ps):
    old = np.array(base["picks"]) + s.offsets[:-1]
    original = s.unpack(old, *costs)
    c = costs[0]
    if (
        original["actions"] != base["actions"]
        or abs(original["fine"] - base["regret"]) > 1e-5
    ):
        raise ValueError("Changed costs")

    def counts(idx):
        return np.asarray(matrix[:, idx].sum(1)).ravel().astype(int)

    median = np.array([int(sum(p > 0.5)) for p in ps])
    old_count = counts(old)
    best = original["fine"] + penalty(old_count, ps)
    gap = best - original["fine"] - penalty(median, ps)

    def result(idx, value, status):
        item = s.unpack(idx, *costs)
        return {
            **item,
            "status": status,
            "counts": counts(idx).tolist(),
            "median": median.tolist(),
            "objective": value,
            "parent_objective": best,
        }

    if gap < 1e-9:
        return result(old, best, "median")
    # The best possible count improvement bounds every nonnegative local cost.
    keep = np.flatnonzero(c <= original["fine"] + gap + 1e-6)
    active = matrix[:, keep]
    row = np.repeat(np.arange(len(ps)), list(map(len, ps)))
    p = np.concatenate(ps)
    # c(x) + sum(counts) - 2*sum(p_j*u_j) + sum(p).
    # For integral counts the optimum gives mass to the largest tails first.
    connect = csc_matrix(
        (np.ones(len(row)), (row, np.arange(len(row)))), shape=(len(ps), len(p))
    )
    pad = csc_matrix((s.A.shape[0], len(p)))
    mat = vstack(
        (hstack((s.A[:, keep], pad)), hstack((-active, connect))), format="csc"
    )
    obj = np.r_[c[keep] + np.asarray(active.sum(0)).ravel(), -2 * p]
    constraints = LinearConstraint(
        mat, np.r_[s.lo, np.full(len(ps), -np.inf)], np.r_[s.hi, np.zeros(len(ps))]
    )
    binary = np.r_[np.ones(len(keep)), np.zeros(len(p))]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        sol = milp(
            obj,
            integrality=binary,
            bounds=Bounds(0, 1),
            constraints=constraints,
            options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
        )
    if not sol.success:
        if sol.status == 1 or "HiGHS Status 16: Solution limit reached" in sol.message:
            return {
                "status": "limit",
                "median": median.tolist(),
                "parent_objective": best,
            }
        raise ValueError(sol.message)
    idx = keep[np.flatnonzero(np.rint(sol.x[: len(keep)]))]
    value = c[idx].sum() + penalty(counts(idx), ps)
    if (
        abs(value - (sol.fun + p.sum())) > 1e-5
        or value > best + 1e-5
        or c[idx].sum() < original["fine"] - 1e-5
    ):
        raise ValueError("Wrong objective")
    if value >= best - 1e-7:
        return result(old, best, "retained")
    return result(idx, float(value), "improved")
