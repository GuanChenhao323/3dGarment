"""Panel-wise joint normalizers over observed masks and incident sewing options."""

import numpy as np
import torch


def pool(z, group, n):
    idx = group.expand(len(z), -1)
    peak = z.new_full((len(z), n), -torch.inf).scatter_reduce_(
        1, idx, z.detach(), "amax"
    )
    return (
        peak
        + torch.zeros_like(peak)
        .scatter_add_(1, idx, (z - peak.gather(1, idx)).exp())
        .log()
    )


def groups(width):
    return torch.repeat_interleave(torch.arange(len(width)), torch.as_tensor(width))


class Tuples:
    def __init__(self, keys, width, y):
        self.base = torch.as_tensor(np.cumsum([0, *width[:-1]]), dtype=torch.long)
        self.index = groups(width)
        if not torch.equal(self.index[y], torch.arange(len(keys)).expand_as(y)):
            raise ValueError("Label outside group")
        masks = [k[0] for k in keys if len(k) == 1]
        if len(masks) != len(set(masks)) or set(masks) != {p for k in keys for p in k}:
            raise ValueError("Panel coverage")
        sizes = []
        targets = []
        opts = []
        rows = []
        count = 0
        for p in masks:
            ids = [j for j, k in enumerate(keys) if p in k]
            codes, inv = np.unique(y[:, ids].numpy(), axis=0, return_inverse=True)
            targets.append(count + inv.reshape(-1))
            sizes.append(len(codes))
            a, b = np.nonzero(codes != self.base[ids].numpy())
            rows.append(a + count)
            opts.append(codes[a, b])
            count += len(codes)
        self.take = torch.as_tensor(np.concatenate(opts), dtype=torch.long)
        self.rows = torch.as_tensor(np.concatenate(rows), dtype=torch.long)
        self.group = groups(sizes)
        self.targets = torch.as_tensor(np.stack(targets, axis=1), dtype=torch.long)
        self.count = count
        self.sizes = sizes
        self.absent = self.base[self.index[self.take]]

    def scores(self, z):
        values = z.index_select(1, self.take) - z.index_select(1, self.absent)
        return z.new_zeros(len(z), self.count).scatter_add_(
            1, self.rows.expand(len(z), -1), values
        )

    def nll(self, z, idx):
        s = self.scores(z)
        return (
            pool(s, self.group, len(self.sizes)) - s.gather(1, self.targets[idx])
        ).sum(1)


class Objective:
    def __init__(self, keys, width, y, direct, parent):
        self.group = groups(width)
        self.y = y
        self.parent = parent
        self.n = sum(direct)
        self.frequency = torch.tensor([len(set(k)) for k in keys])
        if not torch.equal(groups(direct)[parent], self.group):
            raise ValueError("Invalid structural parents")
        self.typed = Tuples(keys, width, y)
        self.address = Tuples(keys, direct, parent[y])

    def loss(self, z, idx, arm):
        y = self.y[idx]
        local = pool(z, self.group, y.shape[1]) - z.gather(1, y)
        if arm == "repeat":
            aux = (local * self.frequency).sum(1)
        elif arm == "address":
            aux = self.address.nll(pool(z, self.parent, self.n), idx)
        elif arm == "incident":
            aux = self.typed.nll(z, idx)
        else:
            raise ValueError("Unknown training objective")
        return 0.5 * (local.sum(1) + aux).mean()
