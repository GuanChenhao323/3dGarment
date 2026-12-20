"""Assemble compatible cyclic panel neighborhoods predicted by different models."""

from collections import Counter, defaultdict
from dataclasses import dataclass

import networkx as nx
from ordered_drawings import sew_key
from stitch_topology import contour_key

LIMIT = 256


@dataclass(frozen=True)
class Star:
    size: int
    loops: tuple
    ports: tuple

    def interfaces(self):
        return {q: sig for q, _, sig in self.ports}

    def contacts(self, p):
        return tuple(
            sorted([p] * len(self.loops) + [q for q, ix, _ in self.ports for _ in ix])
        )

    def degree(self):
        return len(self.loops) * 2 + sum(len(ix) for _, ix, _ in self.ports)


ABSENT = Star(0, (), ())


def extract(graph):
    sizes, links = graph
    if not sizes or any(n <= 0 for n in sizes.values()):
        raise ValueError("Empty boundary")
    used = set()
    loops = defaultdict(list)
    ports = defaultdict(list)
    bundles = defaultdict(list)
    for a, b, f in links:
        (p, i), (q, j) = sorted([tuple(a), tuple(b)])
        for x, k in ((p, i), (q, j)):
            if not 0 <= k < sizes[x] or (x, k) in used:
                raise ValueError("Invalid port")
            used.add((x, k))
        if f not in (0, 1):
            raise ValueError("Invalid flip")
        if p == q:
            loops[p].append((i, j, f))
        else:
            bundles[p, q].append((i, j, f))
    for (p, q), rows in bundles.items():
        left = tuple(sorted(i for i, _, _ in rows))
        right = tuple(sorted(j for _, j, _ in rows))
        sig = tuple((right.index(j), f) for _, j, f in sorted(rows))
        ports[p].append((q, left, sig))
        ports[q].append((p, right, sig))
    return {
        p: Star(n, tuple(sorted(loops[p])), tuple(sorted(ports[p])))
        for p, n in sizes.items()
    }


def assemble(parts):
    sizes = {p: s.size for p, s in parts.items() if s.size}
    links = []
    ends = {}
    for p, s in parts.items():
        links.extend(((p, i), (p, j), f) for i, j, f in s.loops)
        for q, ix, sig in s.ports:
            ends[p, q] = (ix, sig)
    for (p, q), (left, sig) in ends.items():
        if (q, p) not in ends or ends[q, p][1] != sig:
            raise ValueError("Mismatched neighbor")
        if p < q:
            right = ends[q, p][0]
            links.extend(
                ((p, i), (q, right[k]), f) for i, (k, f) in zip(left, sig, strict=True)
            )
    return dict(sorted(sizes.items())), sorted(links)


def options(drafts):
    names = sorted(set().union(*(g.keys() for g in drafts.values())))
    return {
        p: {source: d.get(p, ABSENT) for source, d in drafts.items()} for p in names
    }


def enumerate_choices(drafts, limit=LIMIT):
    choices = options(drafts)
    domains = {}
    neighbors = {}
    for p, arms in choices.items():
        unique = {}
        for a, s in arms.items():
            unique.setdefault(s, a)
        domains[p] = [(a, s, s.interfaces()) for s, a in unique.items()]
        neighbors[p] = set().union(*(set(t) for _, _, t in domains[p]))
    order = sorted(choices, key=lambda p: (-len(neighbors[p]), p))
    assigned = {}
    output = []

    def visit(j):
        if j == len(order):
            if any(s.size for _, s, _ in assigned.values()):
                output.append({p: a for p, (a, _, _) in assigned.items()})
            return
        p = order[j]
        for entry in domains[p]:
            sig = entry[2]
            if any(
                sig.get(q) != assigned[q][2].get(p)
                for q in neighbors[p]
                if q in assigned
            ):
                continue
            assigned[p] = entry
            visit(j + 1)
            del assigned[p]
            if len(output) > limit:
                return

    visit(0)
    return output[:limit], int(len(output) > limit)


def restore(drafts, pick):
    return assemble({p: drafts[k].get(p, ABSENT) for p, k in pick.items()})


def coverage(drafts, target):
    opts = options(drafts)
    result = {"inventory": 1, "degree": 1, "neighbors": 1}
    for p in sorted(set(target) | set(opts)):
        ref = target.get(p, ABSENT)
        entries = list(opts.get(p, {}).values()) or [ABSENT]
        entries = [s for s in entries if bool(s.size) == bool(ref.size)]
        if not entries:
            return dict.fromkeys(result, 0)
        entries = [s for s in entries if s.degree() == ref.degree()]
        if not entries:
            result["degree"] = 0
        if not any(s.contacts(p) == ref.contacts(p) for s in entries):
            result["neighbors"] = 0
    return result


def multigraph(g):
    m = nx.MultiGraph()
    m.add_nodes_from(g[0])
    m.add_edges_from((a[0], b[0]) for a, b, _ in g[1])
    return m


def profile(g):
    return sorted(d for _, d in g.degree())


def measure(drafts, picks, target):
    gt = multigraph(target)
    degrees = profile(gt)
    sewn = sew_key(target)
    exact = contour_key(*target)
    scores = Counter()
    seen = set()

    def add(g):
        sizes, links = g
        token = tuple(sorted(sizes.items())), tuple(links)
        if token in seen:
            return
        seen.add(token)
        if len(sizes) != len(target[0]) or len(links) != len(target[1]):
            return
        m = multigraph(g)
        if profile(m) != degrees or not nx.is_isomorphic(m, gt):
            return
        scores["graph"] = 1
        if sew_key(g) == sewn:
            scores["sewn"] = 1
            if contour_key(*g) == exact:
                scores["exact"] = 1

    def row():
        return {"n": len(seen), **{k: scores[k] for k in ("graph", "sewn", "exact")}}

    for d in drafts.values():
        add(assemble(d))
    intact = row()
    for pick in picks:
        add(restore(drafts, pick))
    return {
        "intact": intact,
        "union": row(),
        "support": coverage(drafts, extract(target)),
    }
