"""Graph-balanced supervision over distinct valid layouts, used only in training."""

import numpy as np
import torch
from torch.nn import functional as F

from experiments.structure import boundary_energy as base

ARMS = ("observed",)


class Bank:
    def __init__(self, labels, starts, classes):
        plans, inv = np.unique(labels.numpy(), axis=0, return_inverse=True)
        graphs, g = np.unique(classes[plans], axis=0, return_inverse=True)
        self.group = torch.tensor(g.reshape(-1), dtype=torch.long)
        self.target = self.group[torch.tensor(inv.reshape(-1), dtype=torch.long)]
        if not np.array_equal(graphs[self.target.numpy()], classes[labels.numpy()]):
            raise ValueError("Different graph label")
        self.count = len(graphs)
        self.multiplicity = torch.bincount(self.group)
        i, j = np.nonzero(plans != starts)
        self.rows = len(plans)
        self.shift = torch.tensor(starts, dtype=torch.long)
        self.index = torch.tensor(np.stack((i, plans[i, j])), dtype=torch.long)
        self.size = (self.rows, len(classes))
        self.op = torch.sparse_coo_tensor(
            self.index, torch.ones(len(i)), self.size
        ).coalesce()
        self.plans = plans

    def scores(self, z, slots):
        # Every legal layout uses exactly one option at each slot, including skips.
        relative = z - z.index_select(1, self.shift).index_select(1, slots)
        s = torch.sparse.mm(self.op.to(z), relative.T).T
        return base.pool(s, self.group, self.count) - self.multiplicity.to(z).log()


class Objective(base.Objective):
    def __init__(self, keys, vocab, width, y, parent):
        from decode_boundary_bundles import Decoder

        super().__init__(keys, vocab, width, y, parent)
        dec = Decoder(keys, vocab)
        self.parent = parent
        self.slots = torch.tensor(dec.groups)
        classes = np.array(
            [
                int(bool(v)) if len(k) == 1 else len(v)
                for k, seq in zip(keys, vocab, strict=True)
                for v in seq
            ]
        )
        self.bank = Bank(parent[y], dec.offsets[:-1], classes)
        for i in range(0, self.bank.rows, 128):
            picks = self.bank.plans[i : i + 128]
            x = np.zeros((len(picks), len(classes)))
            np.put_along_axis(x, picks, 1.0, axis=1)
            v = dec.A @ x.T
            if (v < dec.lo[:, None]).any() or (v > dec.hi[:, None]).any():
                raise ValueError("Invalid layout")
        self.counts = {
            "graphs": self.bank.count,
            "layouts": self.bank.rows,
            "max_layouts": int(self.bank.multiplicity.max()),
        }

    def loss(self, z, idx, arm):
        local = super().loss(z, idx, "joint")
        if arm == "joint":
            return local
        if arm != "observed":
            raise ValueError(arm)
        s = self.bank.scores(base.pool(z, self.parent, len(self.slots)), self.slots)
        return local + F.cross_entropy(s, self.bank.target[idx])
