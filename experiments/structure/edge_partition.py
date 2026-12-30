"""Tighten a product log partition with signed boundary coverage equations."""

import torch

from experiments.structure import boundary_energy as base

ARMS = ("balanced",)


class Balance:
    def __init__(self, matrix):
        # Rows are exact constraints, columns are typed options.
        if (
            matrix.ndim != 2
            or not len(matrix)
            or not ((matrix == 0) | (matrix.abs() == 1)).all()
        ):
            raise ValueError("Expected signed incidence")
        self.n, self.width = matrix.shape
        row, col = matrix.nonzero(as_tuple=True)
        self.row, self.col = row, col
        sign = matrix[row, col]
        self.side = row + (sign < 0).long() * self.n
        self.sign = sign
        if not torch.bincount(self.side, minlength=2 * self.n).all():
            raise ValueError("Missing side")
        degree = matrix.abs().sum(0)
        self.d = torch.zeros(self.n, dtype=degree.dtype).scatter_reduce_(
            0, row, degree[col], "amax"
        )
        weight = torch.zeros(self.width, dtype=torch.float64).scatter_add_(
            0, col, 1 / self.d[row].double()
        )
        if (weight > 1 + 1e-10).any():
            raise ValueError("Not a convex bound")

    def mass(self, p):
        v = p.index_select(1, self.col)
        return (
            p.new_zeros(len(p), 2 * self.n)
            .scatter_add_(1, self.side.expand_as(v), v)
            .chunk(2, 1)
        )

    def step(self, z, prob):
        a, b = self.mass(prob)
        u = ((b + 1e-12).log() - (a + 1e-12).log()) / (2 * self.d.to(z))
        delta = u.index_select(1, self.row) * self.sign.to(z)
        return z.scatter_add(1, self.col.expand_as(delta), delta)

    def check(self, y):
        for ids in y.split(128):
            selected = torch.zeros(len(ids), self.width).scatter_(1, ids, 1.0)
            a, b = self.mass(selected)
            if not torch.equal(a, b) or (a > 1).any():
                raise ValueError("Invalid cover")


def normalize(z, group, n):
    norm = base.pool(z, group, n)
    return norm, (z - norm.index_select(1, group)).exp()


class Objective(base.Objective):
    def __init__(self, keys, vocab, width, y, parent):
        from decode_boundary_bundles import Decoder

        super().__init__(keys, vocab, width, y, parent)
        dec = Decoder(keys, vocab)
        matrix = torch.from_numpy(dec.A[dec.start :].toarray())[:, parent]
        self.balance = Balance(matrix)
        self.balance.check(y)
        self.counts = {
            "edges": self.balance.n,
            "incidences": len(self.balance.row),
            "degree_max": int(self.balance.d.max()),
        }

    def loss(self, z, idx, arm):
        if arm == "joint":
            return super().loss(z, idx, arm)
        if arm != "balanced":
            raise ValueError(arm)
        n = self.y.size(1)
        start, p = normalize(z, self.group, n)
        mass = p[:, self.selected]
        d = self.dist["joint"].to(z)
        panel = z.new_zeros(len(idx), len(d)).scatter_add_(
            1, self.indices.expand_as(mass), mass
        )
        energy = base.score(panel, self.truth[idx], d)
        mid = self.balance.step(z, p)
        part, p = normalize(mid, self.group, n)
        end = self.balance.step(mid, p)
        stop = base.pool(end, self.group, n)
        if (stop.sum(1) > part.sum(1) + 0.003).any() or (
            part.sum(1) > start.sum(1) + 0.003
        ).any():
            raise ValueError("Partition increased")
        return ((stop - z.gather(1, self.y[idx])).sum(1) + energy).mean()
