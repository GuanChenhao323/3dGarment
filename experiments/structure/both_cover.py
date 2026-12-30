"""Exact-cover inference with a zero contribution for unavailable contacts."""

import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import block_diag, coo_matrix, vstack

from experiments.structure.both_loss import operands


class Conditional:
    def __init__(self, search):
        self.search = search
        self.j, self.a, self.b = np.array(operands(search.keys)).T
        self.zero = search.offsets[:-1]
        n = len(search.ind)
        m = len(self.j)
        # x, y are indicators of ABSENCE. Enforce t <= 1-x, t <= 1-y, t+x+y >= 1.
        # COO duplicates sum on self links.
        rows = []
        for i, (a, b) in enumerate(
            zip(self.zero[self.a], self.zero[self.b], strict=True)
        ):
            for r, terms in enumerate(((a,), (b,), (a, b))):
                rows.extend((3 * i + r, k) for k in (*terms, n + i))
        r, c = zip(*rows, strict=True)
        tri = coo_matrix((np.ones(len(r)), (r, c)), shape=(3 * m, n + m))
        A = vstack((block_diag((search.A, coo_matrix((0, m)))), tri), format="csc")
        self.lo = np.r_[search.lo, np.tile([-np.inf, -np.inf, 1], m)]
        self.hi = np.r_[search.hi, np.tile([1, 1, np.inf], m)]
        self.constraints = LinearConstraint(A, self.lo, self.hi)
        self.binary = np.r_[np.ones(n), np.zeros(m)]

    def costs(self, z):
        s = self.search
        z = np.asarray(z, dtype=float)
        if z.shape != s.groups.shape or not np.isfinite(z).all():
            raise ValueError("Bad score")
        logp = z - np.logaddexp.reduceat(z, self.zero)[s.groups]
        base = -logp.copy()
        base[~s.is_panel] += logp[self.zero[s.groups[~s.is_panel]]]
        return np.r_[base, -logp[self.zero[self.j]]]

    def solve(self, z, roster=None):
        s = self.search
        cost = self.costs(z)
        lo = np.zeros(len(cost))
        hi = np.ones(len(cost))
        if roster is not None:
            ids = self.zero[s.panels]
            if roster.shape != ids.shape or roster.dtype != bool:
                raise ValueError("Bad panel flags")
            lo[ids] = hi[ids] = ~roster
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*threads.*"
            )
            sol = milp(
                cost,
                integrality=self.binary,
                bounds=Bounds(lo, hi),
                constraints=self.constraints,
                options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
            )
        if not sol.success:
            if sol.status not in (1, 2):
                raise ValueError(sol.message)
            return {"failure": "node_limit" if sol.status == 1 else "infeasible"}
        bits = np.rint(sol.x)
        if np.max(abs(bits - sol.x)) > 1e-5 or np.any(bits < lo) or np.any(bits > hi):
            raise ValueError("Non-integral assignment")
        ids = np.flatnonzero(bits[: len(s.ind)])
        out = s.unpack(ids, *s.costs(z))
        present = ids != self.zero
        on = present[self.a] & present[self.b]
        if not np.array_equal(bits[len(s.ind) :], on) or (present[self.j] & ~on).any():
            raise ValueError("Broken switch")
        # Recompute directly, without using the correction or auxiliary variables.
        use = s.panels.copy()
        use[self.j] = on
        score = sum(
            float(np.logaddexp.reduce(np.asarray(z[l:r], dtype=float) - float(z[t])))
            for l, r, t, u in zip(self.zero, s.offsets[1:], ids, use, strict=True)
            if u
        )
        if abs(score - sol.fun) > 1e-5 or abs(score - cost @ bits) > 1e-6:
            raise ValueError("Wrong conditional score")
        return {
            "picks": out["picks"],
            "actions": out["actions"],
            "mismatch": 0,
            "regret": round(out["fine"], 7),
            "conditional_nll": round(score, 7),
        }
