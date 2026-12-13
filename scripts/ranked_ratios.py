"""Budgeted sets of executable gather ratios from discrete removal distributions."""

import math

import numpy as np

BUDGET = 5
GRID = 1 - np.linspace(1 - 1 / 1.1, 1 - 1 / 3, 129)


def feasible(donor, receiver):
    """An optimistic mask, before enforcing closure and shared vertices."""
    a, A = donor
    b, B = receiver
    if not (0 <= a <= A and 0 <= b <= B):
        raise ValueError("Invalid length interval")
    return (A * GRID >= b - 3) & (a * GRID <= B + 3)


def groups(weights, masks):
    """Complete-link clusters. Refuse merges without a common admissible target."""
    n = len(weights)
    if (
        weights.shape != (n, n)
        or masks.shape != (n, len(GRID))
        or not np.allclose(weights, weights.T)
    ):
        raise ValueError("Inconsistent links")
    parts = [(i,) for i in range(n)]
    while True:
        choices = []
        for i, a in enumerate(parts):
            for j in range(i):
                b = parts[j]
                v = min(weights[u, t] for u in a for t in b)
                if v >= 0.5 and masks[list(a + b)].all(0).any():
                    choices.append((-v, j, i))
        if not choices:
            return parts
        _, j, i = min(choices)
        parts[j] = tuple(sorted(parts[j] + parts.pop(i)))


def windows(mass, length, mask, k=BUDGET):
    """Rank centers by previously uncovered probability of a 3 mm pass."""
    if (
        mass.shape != GRID.shape
        or mask.shape != GRID.shape
        or length < 0
        or not np.isfinite(length)
        or (mass < 0).any()
        or not np.isclose(mass.sum(), 1)
    ):
        raise ValueError("Invalid posterior")
    hit = np.abs(GRID[:, None] - GRID[None, :]) * length <= 3.0
    rest = mass.copy()
    result = []
    for _ in range(k):
        value = (hit * rest[None, :]).sum(1)
        eligible = np.flatnonzero(mask & (value > 0))
        if not len(eligible):
            break
        i = max(eligible, key=lambda j: (value[j], mass[j], -j))
        result.append((int(i), float(value[i])))
        rest[hit[i]] = 0.0
    return result


def combine(choices, k=BUDGET):
    """Top k products of cell masses with deterministic tie handling."""
    result = [(0.0, ())]
    for options in choices:
        if not options:
            raise ValueError("Empty variable")
        result = sorted(
            (s - math.log(p), v + (i,)) for s, v in result for i, p in options
        )[:k]
    return result


def ranked(parts, pdf, donors, masks, median, k=BUDGET):
    if sorted(i for a in parts for i in a) != list(range(len(median))):
        raise ValueError("Not a partition")
    choices = []
    for a in parts:
        slots = list(a)
        options = windows(
            pdf[slots].mean(0), max(donors[i] for i in a), masks[slots].all(0), k
        )
        if not options:
            if len(slots) != 1:
                raise ValueError("Incompatible merge")
            options = [(median[a[0]], 1.0)]
        choices.append(options)
    result = [tuple(median)]
    for _, v in combine(choices, k):
        new = list(median)
        for a, j in zip(parts, v, strict=True):
            for i in a:
                new[i] = j
        if tuple(new) not in result:
            result.append(tuple(new))
        if len(result) == k:
            break
    return result
