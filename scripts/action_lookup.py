"""Transfer training declarations using only an anonymous generated action stream."""

import math
from collections import Counter, defaultdict
from statistics import median

from anonymous_pattern import END, FREE, NEXT, OPEN, plan
from panel_interfaces import canonical

METHODS = ("exact", "local", "backoff")


def addresses(tokens):
    names, stitches, order = plan(tokens)
    rings = {}
    lo = 0
    for i, t in enumerate(tokens):
        if t in (NEXT, END):
            rings[names[len(rings)]] = bytes(x != FREE for x in tokens[lo:i])
            lo = i + 1
    mate = {}
    for a, b, f in stitches:
        mate[tuple(a)] = (tuple(b), f)
        mate[tuple(b)] = (tuple(a), f)

    def word(p, i):
        return rings[p][i:] + rings[p][:i]

    def step(p, i, d):
        return p, (i + d) % len(rings[p])

    slots = []
    for (a, b, f), pos in zip(stitches, order, strict=True):
        side = (tokens[pos] - OPEN) // 2
        if side:
            a, b = b, a
        joins = tuple(
            mate.get(step(*a, d)) == (step(*b, -d if f else d), f) for d in (-1, 1)
        )
        key = (word(*a), word(*b), f, a[0] == b[0], joins)
        slots.append((pos, side, key))
    return bytes(canonical(tokens)), stitches, slots


def vote(labels):
    if not labels:
        return (0, 0.0)
    counts = Counter(k for k, _ in labels)
    k = min(counts, key=lambda x: (-counts[x], x))
    return (k, median(x for r, x in labels if k == r) if k else 0.0)


def code(label, side):
    role, r = label
    return (
        0
        if not role
        else ["gather", (role - 1) ^ side, min(3.0, max(1.1, math.exp(r)))]
    )


def train(rows):
    full = defaultdict(list)
    local = defaultdict(list)
    support = Counter()
    for tokens, y in rows:
        key, _, slots = addresses(tokens)
        support[key] += 1
        for pos, side, ctx in slots:
            k, value = y[pos]
            if k not in range(5):
                raise ValueError("Missing opening label")
            role = 0 if k < 3 else 1 + ((int(k) - 3) ^ side)
            item = (role, float(value))
            full[key, pos].append(item)
            local[ctx].append(item)
    return (
        support,
        {k: vote(v) for k, v in full.items()},
        {k: vote(v) for k, v in local.items()},
    )


def predict(tokens, tables):
    support, full, local = tables
    key, stitches, slots = addresses(tokens)
    rules = {m: [] for m in METHODS}
    hits = 0
    for pos, side, ctx in slots:
        hits += int(ctx in local)
        rules["exact"].append(code(full[key, pos], side) if support[key] else 0)
        rules["local"].append(code(local.get(ctx, (0, 0.0)), side))
    rules["backoff"] = rules["exact" if support[key] else "local"].copy()
    return key, stitches, rules, support[key], hits
