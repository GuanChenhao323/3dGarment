"""Independent geometry sensitivity and a separate topology-conditioned lower bound."""

from collections import Counter, defaultdict
from itertools import chain

import numpy as np
from scipy.optimize import linear_sum_assignment

from sewable.eval.metrics import UNMATCHED_COST, _geoms, chamfer_2d

EPS = 1e-8
BUDGET = 2.0


def assign(c):
    i, j = linear_sum_assignment(c)
    return tuple(zip(i.tolist(), j.tolist(), strict=True))


def total(c, pairs):
    return float(sum(c[i, j] for i, j in pairs))


def regularize(c, d):
    """Return the least translation cost observed along a weighted Hungarian path."""
    if (
        c.shape != d.shape
        or not np.isfinite(c).all()
        or not np.isfinite(d).all()
        or min(c.shape) < 1
    ):
        raise ValueError("Bad assignment")
    base = assign(c)
    limit = total(c, base) + BUDGET
    best = base
    lo, hi = 0.0, 1.0

    def improve(candidate):
        nonlocal best
        if total(c, candidate) > limit + EPS:
            return False
        if total(d, candidate) < total(d, best) - EPS:
            best = candidate
        return True

    if not improve(assign(d)):
        for _ in range(24):
            # Convex weights cover [0, infinity] for relative translation weight.
            mid = (lo + hi) / 2
            if improve(assign((1 - mid) * c + mid * d)):
                lo = mid
            else:
                hi = mid
    return base, best


def matrices(pred, gt):
    left, right = (_geoms(x, 2.0, "centroid") for x in (pred, gt))
    c = np.array([[chamfer_2d(a.samples, b.samples) for b in right] for a in left])
    c = np.where(np.isfinite(c), c, UNMATCHED_COST)
    pn = [a.name for a in left]
    gn = [b.name for b in right]

    def xyz(pattern, names):
        v = np.array([pattern.panels[k].placement["translation"] for k in names], float)
        if v.shape != (len(names), 3):
            raise ValueError("No translations")
        return v

    d = np.linalg.norm(xyz(pred, pn)[:, None] - xyz(gt, gn)[None], axis=-1)
    return pn, gn, c, d


def components(data):
    sizes, links = data
    successors = {(k, i): (k, (i + 1) % n) for k, n in sizes.items() for i in range(n)}
    mate = {}
    for a, b, f in links:
        if (
            a == b
            or a in mate
            or b in mate
            or a not in successors
            or b not in successors
        ):
            raise ValueError("Invalid endpoints")
        mate[a] = (b, int(f))
        mate[b] = (a, int(f))

    def label(v):
        return (sizes[v[0]], mate[v][1] if v in mate else -1)

    def visit(root):
        order = [root]
        index = {root: 0}
        code = []
        for v in order:
            w = successors[v]
            if w not in index:
                index[w] = len(order)
                order.append(w)
            if v in mate:
                u, flip = mate[v]
                if u not in index:
                    index[u] = len(order)
                    order.append(u)
                code.append((index[w], index[u], flip))
            else:
                code.append((index[w], -1, -1))
        return tuple(code), tuple(order)

    groups = defaultdict(list)
    unseen = set(successors)
    while unseen:
        _, nodes = visit(min(unseen))
        unseen.difference_update(nodes)
        counts = Counter(label(v) for v in nodes)
        rare = min(counts, key=lambda v: (counts[v], v))
        options = [visit(v) for v in nodes if label(v) == rare]
        best = min(x for x, y in options)
        groups[best].append([order for code, order in options if code == best])
    return groups


def blocks(lhs, rhs):
    """Enumerate each component pair's panel maps without multiplying independent symmetries."""
    a, b = components(lhs), components(rhs)
    if {k: len(v) for k, v in a.items()} != {k: len(v) for k, v in b.items()}:
        raise ValueError("Graphs differ")
    result = []
    for key in a:
        block = []
        for source in a[key]:
            line = []
            for target in b[key]:
                choices = set()
                for dest in target:
                    mapping = {
                        (x[0], y[0]) for x, y in zip(source[0], dest, strict=True)
                    }
                    if len({i for i, j in mapping}) != len(mapping) or len(
                        {j for i, j in mapping}
                    ) != len(mapping):
                        raise ValueError("Not a bijection")
                    choices.add(tuple(sorted(mapping)))
                line.append(sorted(choices))
            block.append(line)
        result.append(block)
    return result


def minimum(parts, pn, gn, c):
    """Minimum aggregate panel cost among all successor and flipped-pair preserving maps."""
    pi = {p: i for i, p in enumerate(pn)}
    gi = {g: i for i, g in enumerate(gn)}
    result = []
    for block in parts:
        values = np.zeros((len(block), len(block)))
        best = {}
        for i, row in enumerate(block):
            for j, options in enumerate(row):
                alternatives = [
                    tuple((pi[a], gi[b]) for a, b in candidate) for candidate in options
                ]
                values[i, j], best[i, j] = min((total(c, v), v) for v in alternatives)
        result.extend(chain.from_iterable(best[ij] for ij in assign(values)))
    if sorted(i for i, j in result) != list(range(len(pn))) or sorted(
        j for i, j in result
    ) != list(range(len(gn))):
        raise ValueError("Incomplete graph")
    return total(c, result), tuple(sorted(result))
