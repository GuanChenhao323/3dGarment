"""Prune scale alternatives using a necessary condition on the optimal posterior."""

import numpy as np

from experiments.structure import command_state as law
from experiments.structure import scale_sets


def optimum(w, menus):
    if not np.isfinite(w).all() or any(
        not np.isfinite(m).all() or m.shape[0] != len(w) for m in menus
    ):
        raise ValueError("Bad log weights")
    if not menus:
        return (), 0
    start = [
        law.marginal(w, menus),
        *(tuple(int(np.argmax(m[h])) for m in menus) for h in range(len(w))),
    ]
    winner = min(start, key=lambda ix: (-law.value(w, menus, ix), ix))
    peak = law.value(w, menus, winner)
    nodes = 0
    prepared = []
    for m in menus:
        d = m.T[:, None, :] - m.T[None, :, :]
        floor = d.min(2)
        prepared.append((d - floor[:, :, None], floor))

    def visit(domains):
        nonlocal nodes, peak, winner
        nodes += 1
        while True:
            upper = w.copy()
            for j, ids in enumerate(domains):
                upper += menus[j][:, ids].max(1)
            if np.logaddexp.reduce(upper) < peak - 1e-10:
                return
            cap = np.minimum(1.0, np.exp(upper - peak + 1e-10))
            changed = False
            for j, ids in enumerate(domains):
                if len(ids) == 1:
                    continue
                diff, floor = prepared[j]
                # A global optimum must also maximize its posterior-weighted log score.
                # This upper bound compares each value to every original alternative.
                ok = (floor[ids] + diff[ids] @ cap >= -1e-10).all(1)
                if not ok.any():
                    return
                if not ok.all():
                    domains[j] = ids[ok]
                    changed = True
            if not changed:
                break
        live = [j for j, d in enumerate(domains) if len(d) > 1]
        if not live:
            ix = tuple(int(d[0]) for d in domains)
            score = law.value(w, menus, ix)
            if score > peak or (score == peak and ix < winner):
                winner, peak = ix, score
            return
        j = max(
            live, key=lambda k: float(cap @ np.ptp(menus[k][:, domains[k]], axis=1))
        )
        for id_ in domains[j]:
            nxt = domains.copy()
            nxt[j] = np.array([id_])
            visit(nxt)

    visit([np.arange(s.shape[1]) for s in menus])
    return winner, nodes


def choose(w, scores, independent=False):
    if independent or not scores or any((s.max(axis=1) == 0).all() for s in scores):
        return scale_sets.choose(w, scores, independent)
    opts = []
    menus = []
    for s in scores:
        if not np.isfinite(s).all() or s.min() < 0 or s.max() > 1 + 1e-8:
            raise ValueError("Invalid coverage probability")
        live = np.flatnonzero(s.max(0) > 0)
        if np.any(s[:, live] <= 0):
            raise ValueError("State-specific underflow")
        opts.append(live)
        menus.append(np.log(s[:, live]))
    result, nodes = optimum(w, menus)
    return tuple(int(o[j]) for o, j in zip(opts, result, strict=True)), nodes
