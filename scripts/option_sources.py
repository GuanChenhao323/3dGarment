"""Exact source counts for signed orders and two-endpoint exchange checks."""

import warnings

import numpy as np
from draw_port_components import components
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import bmat, csc_matrix


def columns(dec, witness):
    full = dec.offsets[:-1].copy()
    used = [v[0] for v in witness["assignment"].values()] + [
        v[0] for v in witness["links"]
    ]
    if len(np.unique(dec.groups[used])) != len(used):
        raise ValueError("Repeated group")
    full[dec.groups[used]] = used
    lhs = dec.A @ np.isin(dec.ind, full)
    if np.any(lhs < dec.lo) or np.any(lhs > dec.hi):
        raise ValueError("Bad witness")
    return full


def switches(dec, ports, bases, goal, menu, bank):
    def split(i):
        changes, parts = components(bases[i], goal, ports, dec.panels)
        return (
            sum(any(not menu[c] for _, c in p) for p in parts),
            len(parts),
            len(changes),
            i,
        ), parts

    (_, _, _, i), parts = min(split(i) for i in range(len(bases)))
    base = bases[i]
    bounds = slice(len(dec.keys), dec.start)
    limits = dec.A[bounds, :].toarray()
    start = limits[:, base].sum(1)
    low = start.copy()
    high = start.copy()
    stats = []
    for p in parts:
        group, new = np.array(p).T
        old = base[group]
        delta = (limits[:, new] - limits[:, old]).sum(1)
        low += np.minimum(delta, 0)
        high += np.maximum(delta, 0)
        feasible = bool(
            np.all(start + delta >= dec.lo[bounds])
            and np.all(start + delta <= dec.hi[bounds])
        )
        # A source must supply the entire replacement component, including
        # any choices in it also emitted by another original proposal.
        hits = np.flatnonzero(np.all(bank[:, group] == new, axis=1))
        stats.append(
            {
                "options": new.tolist(),
                "outside": int((~menu[new]).sum()),
                "direct": feasible,
                "support": len(hits),
                "example": int(hits[0]) if len(hits) else None,
            }
        )
    if sum(t["outside"] for t in stats) != int((~menu[goal]).sum()):
        raise ValueError("Partition drift")
    return {
        "anchor": i,
        "parts": stats,
        "box": bool(np.all(low >= dec.lo[bounds]) and np.all(high <= dec.hi[bounds])),
    }


def demand(model, menu):
    dec = model.lib.dec
    absent = dec.offsets[:-1]
    active = model.cols
    possible = np.unique(np.r_[active, absent])
    need = possible[~menu[possible]]
    # A nonempty choice is its column sum. Absence is one minus the
    # column sum of the entire group, even for a group with no states.
    const = need == absent[dec.groups[need]]
    index = np.full(len(menu), -1)
    index[need] = np.arange(len(need))
    rows = []
    cols = []
    vals = []
    for sign, idx in ((1, index[active]), (-1, index[absent[dec.groups[active]]])):
        j = np.flatnonzero(idx >= 0)
        rows.extend(idx[j])
        cols.extend(j)
        vals.extend([sign] * len(j))
    matrix = csc_matrix((vals, (rows, cols)), shape=(len(need), len(active)))
    return need, const.astype(int), matrix


def solve(model, truth, menu, bank, ids):
    if not model.valid:
        return None
    dec = model.lib.dec
    need, const, mat = demand(model, menu)
    support = bank[np.ix_(ids, dec.groups[need])] == need
    _, first = np.unique(np.packbits(support, axis=1), axis=0, return_index=True)
    # Any two sources offering the same usable choices have identical cost.
    first = np.sort(first[support[first].any(1)])
    a = bmat(
        [[model.a, None], [mat, -csc_matrix(support[first].T, dtype=float)]],
        format="csc",
    )
    lo = np.r_[model.lo, np.full(len(need), -np.inf)]
    hi = np.r_[model.hi, -const]
    cost = np.r_[np.zeros(len(model.cols)), np.ones(len(first))]
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*"
        )
        res = milp(
            cost,
            integrality=1,
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(a, lo, hi),
            options={"threads": 1, "mip_rel_gap": 0.0, "time_limit": 45.0},
        )
    if res.status == 2:
        return None
    if not res.success or abs(res.fun - res.mip_dual_bound) > 1e-6:
        raise RuntimeError(res.message)
    x = np.rint(res.x).astype(int)
    lhs = a @ x
    if not np.allclose(x, res.x, atol=1e-6) or np.any(lhs < lo) or np.any(lhs > hi):
        raise ValueError("Invalid source solution")
    assign = {
        u: s for u, options in model.x.items() for s, j in options.items() if x[j]
    }
    links = [t for j, t in model.y.items() if x[j]]
    witness = model.lib.materialize(assign, links, truth, "sewn", 1)
    full = columns(dec, witness)
    supplied = np.asarray(ids)[first[x[len(model.cols) :] == 1]]
    outside = full[~menu[full]]
    cover = bank[np.ix_(supplied, dec.groups[outside])] == outside
    if (
        abs(len(supplied) - res.fun) > 1e-6
        or not np.all(cover.any(0))
        or not np.all((cover & (cover.sum(0) == 1)).any(1))
    ):
        raise ValueError("Incomplete or redundant training sources")
    return {
        "n": len(supplied),
        "ids": supplied.tolist(),
        "outside": outside.tolist(),
        "witness": witness,
    }
