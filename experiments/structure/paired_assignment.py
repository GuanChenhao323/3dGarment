"""Existence of one panel and seam bijection for two programs on the same drawing."""

from collections import defaultdict
from functools import cache, lru_cache

import networkx as nx
from program_relabeling import incidence
from resolve_program_symmetry import peel
from scipy.optimize import linear_sum_assignment

# Four bits per matched port pair: emitted, lookup, emitted+lengths, lookup+lengths.
# The first mask must hold everywhere. The second must fail somewhere, unless zero.
ASK = {
    "height": (1, 0),
    "mode": (2, 0),
    "both": (3, 0),
    "height_only": (1, 2),
    "mode_only": (2, 1),
    "height_length": (4, 0),
    "mode_length": (8, 0),
    "both_length": (12, 0),
    "height_length_only": (4, 8),
    "mode_length_only": (8, 4),
    "length_and_advantage": (4, 2),
}


def accepts(bits, need, miss):
    return bits & need == need and (not miss or not bits & miss)


def verify(source, target, witness, test):
    """Replay the oriented edges without trusting either assignment algorithm."""
    if set(witness) != set(source) or sorted(
        tuple(sorted(t)) for t in witness.values()
    ) != sorted(target):
        raise ValueError("Not a bijection on stitches")
    mapping = {}
    bits = 15
    for s, t in witness.items():
        for a, b in zip(s, t, strict=True):
            if mapping.setdefault(a[0], b[0]) != b[0]:
                raise ValueError("One source panel has two images")
        bits &= test(s, t)
    if len(set(mapping.values())) != len(mapping):
        raise ValueError("Two source panels share an image")
    return bits


def assign(left, right, price):
    """Each feasible entry is (number of failing comparator sites, oriented pairs)."""
    n = len(left)
    if len(right) != n:
        raise ValueError("Unbalanced assignment")
    matrix = [[price(a, b) for b in right] for a in left]
    if n == 1:
        return matrix[0][0]
    # Infinity forbids a match. All finite costs are nonpositive.
    costs = [[float("inf") if x is None else -x[0] for x in row] for row in matrix]
    try:
        ii, jj = linear_sum_assignment(costs)
    except ValueError as err:
        if "infeasible" in str(err):
            return None
        raise
    count = 0
    witness = {}
    for i, j in zip(ii, jj, strict=True):
        c, w = matrix[i][j]
        count += c
        witness.update(w)
    return count, witness


def split(links):
    blocks = defaultdict(list)
    for s in sorted(links):
        blocks[tuple(sorted(a[0] for a in s))].append(s)
    return blocks


def search(source, target, test):
    """Return one witness per feasible question, allowing a fresh witness between questions."""
    if not source or len(source) != len(target):
        return {}
    src, leaves = peel(incidence(source))
    dst, wanted = peel(incidence(target))
    left, right = split(source), split(target)
    core = [key for key in left if all(v in src for v in key)]
    mask = lru_cache(maxsize=None)(test)

    @cache
    def block(a, b, x, y, need, miss):
        def price(s, t):
            best = None
            for ordered in (t, t[::-1]):
                if ordered[0][0] != x or ordered[1][0] != y:
                    continue
                bits = mask(s, ordered)
                if bits & need != need:
                    continue
                cost = int(bool(miss and not bits & miss))
                if best is None or cost > best[0]:
                    best = cost, {s: ordered}
            return best

        return assign(left[a, b], right[tuple(sorted((x, y)))], price)

    def solve(mapping, need, miss):
        failed = 0
        pairs = {}
        for a, b in core:
            result = block(a, b, mapping[a], mapping[b], need, miss)
            if result is None:
                return None
            failed += result[0]
            pairs.update(result[1])
        for (u, degree), strip in leaves.items():

            def price(a, b, u=u):
                if a < u:
                    return block(a, u, b, mapping[u], need, miss)
                return block(u, a, mapping[u], b, need, miss)

            result = assign(strip, wanted[mapping[u], degree], price)
            if result is None:
                return None
            failed += result[0]
            pairs.update(result[1])
        return pairs if not miss or failed else None

    out = {}
    # Equivalent maps can arrive in different orders across processes. Retain
    # the least feasible image of the sorted core for each question separately.
    order = sorted(src)
    best = {}
    questions = {"graph": (0, 0), **ASK}
    candidates = nx.algorithms.isomorphism.MultiGraphMatcher(
        src, dst, node_match=lambda a, b: a["profile"] == b["profile"]
    )
    for mapping in candidates.isomorphisms_iter():
        key = tuple(mapping[v] for v in order)
        for name, (need, miss) in questions.items():
            if name in best and key >= best[name]:
                continue
            w = solve(mapping, need, miss)
            if name == "graph" and w is None:
                raise ValueError("Invalid graph extension")
            if w is not None:
                out[name] = w
                best[name] = key
    for k, witness in out.items():
        if not accepts(verify(source, target, witness, test), *ASK.get(k, (0, 0))):
            raise ValueError("Failed witness replay")
    return {k: out[k] for k in questions if k in out}
