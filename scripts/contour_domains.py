"""Necessary interval tests under arbitrary panel and endpoint reassignment."""

from collections import defaultdict

from seam_reach import floor_error


def injection(domains):
    """Augment a bipartite matching. Return a target-to-slot injection or None."""
    owner = {}

    def visit(v, seen):
        for q in sorted(domains[v]):
            if q in seen:
                continue
            seen.add(q)
            if q not in owner or visit(owner[q], seen):
                owner[q] = v
                return True
        return False

    if not all(
        visit(v, set()) for v in sorted(domains, key=lambda v: (len(domains[v]), v))
    ):
        return None
    return {v: q for q, v in owner.items()}


def cyclic(choices, n):
    """Union of all increasing cyclic embeddings of this ordered list into n slots."""
    if not choices or any(not x for x in choices) or len(choices) > n:
        return None
    root = min(range(len(choices)), key=lambda j: len(choices[j]))
    seq = choices[root:] + choices[:root]
    support = [set() for x in seq]
    for start in sorted(seq[0]):
        legal = [sorted((v - start) % n for v in x if v != start) for x in seq[1:]]
        left = [0]
        for opts in legal:
            a = next((x for x in opts if x > left[-1]), n)
            if a == n:
                break
            left.append(a)
        if len(left) != len(seq):
            continue
        support[0].add(start)
        upper = n
        for j in range(len(seq) - 1, 0, -1):
            valid = [x for x in legal[j - 1] if left[j - 1] < x < upper]
            support[j].update((x + start) % n for x in valid)
            upper = valid[-1]
    if not support[0]:
        return None
    return support[-root:] + support[:-root] if root else support


def panel_filter(domains, rings, sizes, ordered):
    ends = {}
    hosts = {}
    for t, ring in rings.items():
        common = set.intersection(*({p for p, j in domains[a]} for a in ring))
        hosts[t] = set()
        for a in ring:
            ends[a] = set()
        for p in sorted(common):
            choices = [{j for q, j in domains[a] if q == p} for a in ring]
            if ordered:
                choices = cyclic(choices, sizes[p])
                if choices is None:
                    continue
            elif injection(dict(enumerate(choices))) is None:
                continue
            hosts[t].add(p)
            for a, v in zip(ring, choices, strict=True):
                ends[a].update((p, j) for j in v)
    if injection(hosts) is None:
        return None
    fixed = {next(iter(v)): t for t, v in hosts.items() if len(v) == 1}
    return {
        a: {u for u in opts if fixed.get(u[0], a[0]) == a[0]}
        for a, opts in ends.items()
    }


def compatible(op, x, y, lengths):
    return (
        x != y
        and (x[0] == y[0]) == (op[1][0] == op[2][0])
        and floor_error(op, lengths[x], lengths[y]) <= 3.00001
    )


def validate(rings, sizes, ops, lengths, solution, ordered, fixed):
    panels = {}
    used = set()
    for t, ring in rings.items():
        ids = [solution[a] for a in ring]
        p = ids[0][0]
        if (
            any(u[0] != p or not 0 <= u[1] < sizes[p] or u in used for u in ids)
            or len(set(ids)) != len(ids)
            or (fixed is not None and fixed.get(t) != p)
        ):
            raise ValueError("Assignment is not injective")
        panels[t] = p
        used.update(ids)
        if ordered:
            steps = [(j - ids[0][1]) % sizes[p] for _, j in ids]
            if steps != sorted(steps):
                raise ValueError("Contour order changed")
    if len(set(panels.values())) != len(rings) or not all(
        compatible(op, solution[op[1]], solution[op[2]], lengths) for op in ops
    ):
        raise ValueError("Panel collision or unreachable seam")


def search(rings, sizes, ops, lengths, ordered=True, fixed=None, limit=96):
    valid = defaultdict(set)
    for u in lengths:
        valid[u[0]].add(u)
    start = {}
    for t, ring in rings.items():
        pool = {
            u
            for p, n in sizes.items()
            if n >= len(ring) and (fixed is None or fixed.get(t) == p)
            for u in valid[p]
        }
        for a in ring:
            start[a] = pool
    flat = [a for op in ops for a in op[1:3]]
    if not flat or len(flat) != len(set(flat)) or set(flat) != start.keys():
        raise ValueError("Sewn endpoints must be unique and complete")
    nodes = 0

    def branch(d):
        nonlocal nodes
        if nodes >= limit:
            return "unknown", None
        nodes += 1
        while True:
            if any(not v for v in d.values()):
                return "excluded", None
            v = panel_filter(d, rings, sizes, ordered)
            if v is None:
                return "excluded", None
            for op in ops:
                a, b = op[1:3]
                left = {
                    x for x in v[a] if any(compatible(op, x, y, lengths) for y in v[b])
                }
                if not left:
                    return "excluded", None
                v[b] = {
                    y for y in v[b] if any(compatible(op, x, y, lengths) for x in left)
                }
                v[a] = left
            if v == d:
                break
            d = v
        choices = [a for a in d if len(d[a]) > 1]
        if not choices:
            solution = {a: next(iter(v)) for a, v in d.items()}
            validate(rings, sizes, ops, lengths, solution, ordered, fixed)
            return "assigned", solution
        a = min(choices, key=lambda a: (len(d[a]), a))
        for x in sorted(d[a]):
            answer = branch({**d, a: {x}})
            if answer[0] != "excluded":
                return answer
        return "excluded", None

    status, witness = branch(start)
    return {
        "status": status,
        "nodes": nodes,
        "witness": [[a, b] for a, b in sorted((witness or {}).items())],
    }
