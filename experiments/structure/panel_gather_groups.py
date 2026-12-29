"""Partition gathers using the two roles of anonymous panels."""

from fractions import Fraction

from experiments.structure import shared_gather_intervals as bound


def partitions(pairs):
    graph = {}
    for a, b in pairs:
        u, v = (0, a), (1, b)
        graph.setdefault(u, set()).add(v)
        graph.setdefault(v, set()).add(u)
    labels = {}
    sides = []
    for key in graph:
        if key in labels:
            continue
        stack = [key]
        counts = [0, 0]
        while stack:
            v = stack.pop()
            if v in labels:
                continue
            labels[v] = len(sides)
            counts[v[0]] += 1
            stack.extend(graph[v])
        sides.append(int(counts[1] < counts[0]))
    ids = [labels[0, a] for a, b in pairs]
    return {
        "pair": bound.groups(pairs),
        "donor": bound.groups(a for a, b in pairs),
        "receiver": bound.groups(b for a, b in pairs),
        "component": bound.groups(ids),
        "small": bound.groups(
            (k, p[sides[k]]) for k, p in zip(ids, pairs, strict=True)
        ),
    }


def assess(blocks, rows, relative, ease):
    scales = [Fraction(str(s[2])) if relative else Fraction(1) for s in rows]
    bounds = []
    for (ratio, length, _, _), scale in zip(rows, scales, strict=True):
        lo, hi = bound.interval(ratio, length)
        bounds.append((lo / scale, hi / scale))
    values = []
    bad = conflict = protected = 0
    for ids in blocks:
        a, b = bound.combine(bounds, ids)
        missed = [j for j in ids if not rows[j][3]]
        if a > b:
            values.append(None)
            bad += 1
            if missed:
                c, d = bound.combine(bounds, missed)
                if c > d:
                    conflict += 1
            else:
                protected += 1
        else:
            x = (a + b) / 2
            for j in ids:
                bound.validate(float(x * scales[j]), rows[j][0], rows[j][1])
            values.append(str(x))
    return {
        "groups": len(blocks),
        "bad": bad,
        "gather": int(not bad),
        "full": int(not bad and ease),
        "miss_conflict": int(conflict > 0),
        "collateral": int(bad > 0 and not conflict),
        "only_correct": int(protected > 0),
    }, values
