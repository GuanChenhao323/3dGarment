"""Count structural and operation categories across slots during training only."""

import torch

from experiments.structure import boundary_energy as base

ARMS = ("local", "inventory", "program")


def category(key, choice, types, arm):
    if arm not in ARMS:
        raise ValueError("Unknown grouping")
    if not choice:
        return None
    if len(key) == 1:
        info = (1, sum(choice))
    else:
        if len(types) != len(choice) or not all(c in range(7) for c in types):
            raise ValueError("Missing operation types")
        counts = (
            types.count(0),
            sum(1 <= c <= 2 for c in types),
            sum(c >= 3 for c in types),
        )
        info = (2, *counts) if arm == "program" else (2, len(types))
    return (tuple(key), *info) if arm == "local" else info


def grouping(keys, vocab, bank, arm):
    index = {None: 0}
    labels = []
    h = 0
    for key, opts in zip(keys, vocab, strict=True):
        for choice in opts:
            entries = bank[h]
            h += 1
            for types, _, _ in entries or [((), None, None)]:
                code = category(key, choice, types, arm)
                labels.append(index.setdefault(code, len(index)))
    if h != len(bank):
        raise ValueError("Different refinement bank")
    return torch.tensor(labels), len(index)


def penalty(prob, labels, code, n):
    mass = prob.new_zeros(len(prob), n).scatter_add_(1, code.expand_as(prob), prob)
    target = code[labels]
    residual = mass.scatter_add(1, target, -torch.ones_like(target, dtype=prob.dtype))
    return 0.5 * residual[:, 1:].square().sum(1)


class Objective(base.Objective):
    def __init__(self, keys, vocab, width, y, parent, bank):
        super().__init__(keys, vocab, width, y, parent)
        self.mapping = {a: grouping(keys, vocab, bank, a) for a in ARMS}
        if any(len(code) != len(parent) for code, _ in self.mapping.values()):
            raise ValueError("Different expansion")

    def loss(self, z, idx, arm):
        norm = base.pool(z, self.group, self.y.size(1))
        prob = (z - norm[:, self.group]).exp()
        added = penalty(prob, self.y[idx], *self.mapping[arm])
        return super().loss(z, idx, "joint") + added.mean()
