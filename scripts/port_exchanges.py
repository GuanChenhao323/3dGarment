"""Minimal exchanges preserving equality of requested and supplied stitch ports."""

from anonymous_pattern import LIMIT
from boundary_bundles import compile_actions
from decode_boundary_bundles import covered


def owners(plan):
    a = {}
    for k, v in plan.items():
        if len(k) == 2:
            for p in covered(k, v):
                if p in a:
                    raise ValueError("Repeated endpoint")
                a[p] = k
    if set(a) != {p for k, v in plan.items() if len(k) == 1 for p in covered(k, v)}:
        raise ValueError("Invalid mask")
    return a


def components(left, right, a, b):
    """Both sparse plans use () for absence. Owners are checked once per parent."""
    change = {
        k for k in left.keys() | right.keys() if left.get(k, ()) != right.get(k, ())
    }
    parent = {k: k for k in change}

    def find(k):
        r = k
        while parent[r] != r:
            r = parent[r]
        while k != r:
            parent[k], k = r, parent[k]
        return r

    for p in a.keys() | b.keys():
        u = a.get(p, p[:1])
        v = b.get(p, p[:1])
        if u != v:
            parent[find(u)] = find(v)
    parts = {}
    for k in sorted(change):
        parts.setdefault(find(k), []).append(k)
    return list(parts.values())


def exchange(left, right, keys):
    return left | {k: right.get(k, ()) for k in keys}


def legal_actions(plan):
    if sum(len(v) + 1 for k, v in plan.items() if len(k) == 1 and v) > LIMIT or not any(
        v for k, v in plan.items() if len(k) == 2
    ):
        return None
    try:
        return compile_actions(plan)
    except ValueError as err:
        if str(err) != "Too many open seams":
            raise
        return None
