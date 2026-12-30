"""Preserve mask marginals while changing the odds ratios of panel-degree pairs."""

import warnings

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack
from scipy.special import softmax

from experiments.structure.train_degree_forest import check, degree, sizes


def balance(kernel, left, right):
    """Return log relative density, leaving both input marginals unchanged."""
    k = np.asarray(kernel, dtype=np.float64)
    check(
        k.shape == (len(left), left.shape[1], right.shape[1])
        and all(np.isfinite(v).all() and v.min() > 0 for v in (k, left, right))
    )
    check(all(np.max(np.abs(v.sum(1) - 1)) < 1e-10 for v in (left, right)))
    beta = np.ones_like(right)
    pending = np.arange(len(k))
    out = np.empty_like(k)
    worst = 0.0
    for step in range(262144):
        alpha = 1 / np.einsum("nij,nj->ni", k, beta * right)
        beta = 1 / np.einsum("nij,ni->nj", k, alpha * left)
        if step < 3 or (step + 1) % 8 == 0:
            ratio = alpha[:, :, None] * k * beta[:, None, :]
            err = np.maximum(
                np.max(np.abs(np.einsum("nij,nj->ni", ratio, right) - 1), axis=1),
                np.max(np.abs(np.einsum("nij,ni->nj", ratio, left) - 1), axis=1),
            )
            done = err < 1e-8
            if done.any():
                worst = max(worst, float(err[done].max()))
                out[pending[done]] = ratio[done]
                if done.all():
                    check(np.isfinite(out).all() and out.min() > 0)
                    return np.log(out), int(step + 1), worst
                pending, k, beta, left, right = (
                    v[~done] for v in (pending, k, beta, left, right)
                )
    raise ValueError("Matrix scaling failed to converge")


class Forest:
    def __init__(self, s, graph):
        self.search = s
        self.edges = graph["edges"]
        self.sizes = sizes(graph)
        self.widths = [a * b for a, b in self.sizes]
        self.starts = np.cumsum([0] + self.widths)
        self.bins = []
        self.counts = []
        for i, values in enumerate(graph["states"]):
            check(
                len(s.keys[i]) == 1
                and sorted({degree(v) for v in s.vocab[i]}) == values
            )
            self.bins.append(np.array([values.index(degree(v)) for v in s.vocab[i]]))
            self.counts.append(len(values))
        # The transport for each edge must have row and column sums equal to the
        # selected degree indicators. Integral masks force integral transports.
        mat = []
        r = 0
        n = len(s.ind)
        for j, (a, b) in enumerate(self.edges):
            nx, ny = self.sizes[j]
            for slot, start in ((a, r), (b, r + nx)):
                mat.extend(
                    (start + h, s.offsets[slot] + m, -1)
                    for m, h in enumerate(self.bins[slot])
                )
            for u in range(nx):
                for v in range(ny):
                    col = n + self.starts[j] + u * ny + v
                    mat.extend([(r + u, col, 1), (r + nx + v, col, 1)])
            r += nx + ny
        rows, cols, d = zip(*mat)
        extra = coo_matrix((d, (rows, cols)), shape=(r, n + self.starts[-1]))
        self.A = vstack(
            [hstack([s.A, csr_matrix((len(s.lo), self.starts[-1]))]), extra],
            format="csc",
        )
        self.lo = np.r_[s.lo, np.zeros(r)]
        self.hi = np.r_[s.hi, np.zeros(r)]
        self.integer = np.r_[np.ones(n), np.zeros(self.starts[-1])]

    def marginals(self, z):
        check(z.dtype == np.float64 and np.isfinite(z).all())
        p = []
        for i, bins in enumerate(self.bins):
            w = softmax(
                z[:, self.search.offsets[i] : self.search.offsets[i + 1]], axis=1
            )
            p.append(
                np.stack(
                    [w[:, bins == j].sum(1) for j in range(self.counts[i])], axis=1
                )
            )
        return p

    def scale(self, kernels, marg):
        pieces = []
        stats = []
        for i, (a, b) in enumerate(self.edges):
            k = kernels[:, self.starts[i] : self.starts[i + 1]].reshape(
                len(kernels), *self.sizes[i]
            )
            table, n, err = balance(k, marg[a], marg[b])
            pieces.append(table.reshape(len(k), -1))
            stats.append((n, err))
        return np.concatenate(pieces, axis=1), [
            max(n for n, e in stats),
            max(e for n, e in stats),
        ]

    def selected(self, ids):
        s = self.search
        state = [v[ids[i] - s.offsets[i]] for i, v in enumerate(self.bins)]
        return self.starts[:-1] + [
            state[a] * self.sizes[j][1] + state[b]
            for j, (a, b) in enumerate(self.edges)
        ]

    def solve(self, z, lift, original):
        s = self.search
        fine, broad = s.costs(z)
        c = np.r_[fine, -lift]
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore", message="Unrecognized options detected.*threads.*"
            )
            opt = milp(
                c,
                integrality=self.integer,
                bounds=Bounds(0, 1),
                constraints=LinearConstraint(self.A, self.lo, self.hi),
                options={"threads": 1, "mip_rel_gap": 0.0, "node_limit": 2000},
            )
        if opt.status == 1:
            return {"failure": "node_limit"}
        if not opt.success:
            raise ValueError(opt.message)
        bits = np.rint(opt.x)
        val = self.A @ bits
        ids = np.flatnonzero(bits[: len(fine)])
        cells = np.flatnonzero(bits[len(fine) :])
        check(
            np.all((bits == 0) | (bits == 1))
            and np.all(self.lo <= val)
            and np.all(self.hi >= val)
            and np.array_equal(s.groups[ids], np.arange(len(s.keys)))
            and np.array_equal(cells, self.selected(ids))
            and abs(c @ bits - opt.fun) < 1e-5
            and abs(opt.fun - opt.mip_dual_bound) < 1e-5
        )
        upper = fine[original].sum() - lift[self.selected(original)].sum()
        check(opt.fun <= upper + 1e-5)
        if abs(opt.fun - upper) < 1e-7:
            ids = original
        o = s.unpack(ids, fine, broad)
        return {
            "actions": o["actions"],
            "picks": o["picks"],
            "regret": round(o["fine"], 7),
            "mismatch": 0,
            "paired": float(lift[self.selected(ids)].sum()),
            "gain": float(upper - opt.fun),
        }
