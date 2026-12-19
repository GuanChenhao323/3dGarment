"""Find a joint panel, link and typed-command witness for a reference program."""

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from anonymous_pattern import LIMIT
from audit_ordered_instructions import annotated, levels, quality, rings
from audit_realized_graphs import named
from boundary_bundles import compile_actions
from plan_typed_links import attach
from read_bundle_roles import emit


@dataclass(frozen=True, order=True)
class State:
    slot: str
    col: int
    edges: tuple
    cost: int


def mark(code, log, second):
    op = emit((code - 2 if code > 4 else code, log), 0)
    if op == 0:
        return ("seam_equal", False, None, None)
    return (op[0], op[1] == second, op[2], None)


class Library:
    def __init__(self, dec, bank):
        self.dec = dec
        self.bank = bank
        self.masks = defaultdict(list)
        self.links = defaultdict(list)
        self.offsets = np.cumsum([0] + [max(1, len(x)) for x in bank])
        for g, (key, options) in enumerate(zip(dec.keys, dec.vocab, strict=True)):
            if options[0]:
                raise ValueError("Missing absence")
            for j, opt in enumerate(options[1:], 1):
                col = int(dec.offsets[g]) + j
                if len(key) == 1:
                    self.masks[sum(opt)].append((key[0], col, opt))
                    continue
                for h, (types, logs, _) in enumerate(bank[col]):
                    edges = {}
                    for (i, l, f), code, val in zip(opt, types, logs, strict=True):
                        a, b = (key[0], i), (key[1], l)
                        for endpoint, peer, side in (
                            (a, b, f // 2),
                            (b, a, 1 - f // 2),
                        ):
                            edges[endpoint] = (peer, f % 2, mark(code, val, side))
                    if len(edges) != 2 * len(opt):
                        raise ValueError("Repeated endpoint")
                    for slot in sorted(set(key)):
                        indices = tuple(sorted(i for p, i in edges if p == slot))
                        self.links[key[0] == key[1], slot, indices].append(
                            (col, h, edges)
                        )

    def states(self, u, size, ports, mode):
        states = []
        for slot, col, mask in self.masks[len(ports)]:
            if mode == "identity" and slot != u:
                continue
            if mode != "sewn" and len(mask) != size:
                continue
            positions = tuple(i for i, b in enumerate(mask) if b)
            for shift in range(len(ports) or 1):
                dest = positions[shift:] + positions[:shift]
                if ports and mode != "sewn":
                    offset = (dest[0] - ports[0]) % size
                    if mode == "identity" and offset:
                        continue
                    if any(
                        (x + offset) % size != y
                        for x, y in zip(ports, dest, strict=True)
                    ):
                        continue
                mapping = [-1] * size
                for x, y in zip(ports, dest, strict=True):
                    mapping[x] = y
                states.append(State(slot, col, tuple(mapping), len(mask) + 1))
        return states

    def materialize(self, assignment, picks, truth, mode, threshold):
        dec = self.dec
        selected = {}
        indices = [0] * len(dec.keys)
        logits = np.zeros(self.offsets[-1])
        for col, h in [(s.col, 0) for s in assignment.values()] + picks:
            g = dec.groups[col]
            key = dec.keys[g]
            if key in selected:
                raise ValueError("Repeated group")
            indices[g] = int(col - dec.offsets[g])
            selected[key] = dec.vocab[g][indices[g]]
            logits[self.offsets[col] + h] = 1.0
        actions = compile_actions(selected)
        if len(actions) > LIMIT:
            raise ValueError("Action budget")
        v = attach(dec, {"actions": actions, "picks": indices}, self.bank, logits)
        verified = levels(annotated(named(v), ops=v["operations"]), truth)
        if verified[mode] < threshold:
            raise ValueError(f"Invalid {mode} witness {threshold} vs {verified}")
        return {
            "assignment": {k: [s.col, list(s.edges)] for k, s in assignment.items()},
            "links": picks,
            "checked": verified,
        }


class Join:
    def __init__(self, lib, u, v, required, domains):
        self.u, self.v = u, v
        self.left = {}
        self.right = {}
        self.scores = {}
        for a in domains[u]:
            self.left[a] = (a.slot, tuple(a.edges[i] for i, _, _, _ in required))
        for b in domains[v]:
            self.right[b] = (b.slot, tuple(b.edges[j] for _, j, _, _ in required))
        rhs = set(self.right.values())
        for slot, source in sorted(set(self.left.values())):
            # Self-joins list both directed endpoints.
            indices = tuple(sorted(source))
            for col, h, edges in lib.links.get((u == v, slot, indices), ()):
                values = [edges[slot, i] for i in source]
                other = (values[0][0][0], tuple(w[0][1] for w in values))
                if other not in rhs:
                    continue
                if any(
                    f != w[1] for (_, _, f, _), w in zip(required, values, strict=True)
                ):
                    continue
                score = min(
                    quality(w[2], q)
                    for (*_, q), w in zip(required, values, strict=True)
                )
                key = ((slot, source), other)
                if key not in self.scores or self.scores[key][0] < score:
                    self.scores[key] = (score, col, h)

    def filter(self, d, threshold):
        if self.u == self.v:
            d[self.u] = [
                a
                for a in d[self.u]
                if self.scores.get((self.left[a], self.right[a]), (0,))[0] >= threshold
            ]
            return
        left = {self.left[a] for a in d[self.u]}
        right = {self.right[a] for a in d[self.v]}
        good_l = set()
        good_r = set()
        for (x, y), (score, _, _) in self.scores.items():
            if score >= threshold and x in left and y in right:
                good_l.add(x)
                good_r.add(y)
        d[self.u] = [a for a in d[self.u] if self.left[a] in good_l]
        d[self.v] = [a for a in d[self.v] if self.right[a] in good_r]

    def pick(self, state):
        _, col, h = self.scores[self.left[state[self.u]], self.right[state[self.v]]]
        return (col, h)


def reduce_domains(d, joins, level):
    while True:
        if not all(d.values()):
            return False
        total = sum(map(len, d.values()))
        fixed = {}
        for u, candidates in d.items():
            slot = candidates[0].slot
            if all(s.slot == slot for s in candidates):
                if slot in fixed:
                    return False
                fixed[slot] = u
        for u, row in d.items():
            d[u] = [s for s in row if fixed.get(s.slot, u) == u]
        for join in joins:
            join.filter(d, level)
        if (
            not all(d.values())
            or sum(min(s.cost for s in row) for row in d.values()) > LIMIT
        ):
            return False
        if sum(map(len, d.values())) == total:
            return True


def find(d, joins, level, visits, cap):
    visits[0] += 1
    if visits[0] > cap:
        raise TimeoutError("Incomplete search")
    if not reduce_domains(d, joins, level):
        return None
    multi = [(len(x), k) for k, x in d.items() if len(x) > 1]
    if not multi:
        return {u: z[0] for u, z in d.items()}
    _, u = min(multi)
    for candidate in d[u]:
        win = find({**d, u: [candidate]}, joins, level, visits, cap)
        if win:
            return win
    return None


def solve(lib, target, truth, mode, cap=10000):
    sizes, marks = target
    ports = {u: tuple(i for i in range(n) if (u, i) in marks) for u, n in sizes.items()}
    domains = {u: lib.states(u, n, ports[u], mode) for u, n in sizes.items()}
    req = defaultdict(list)
    for (u, i), ((v, j), f, q) in sorted(marks.items()):
        if u <= v:
            req[u, v].append((i, j, f, q))
    joins = []
    if all(domains.values()):
        for (u, v), edges in sorted(req.items(), key=lambda kv: -len(kv[1])):
            join = Join(lib, u, v, edges, domains)
            joins.append(join)
            join.filter(domains, 1)
            if not domains[u] or not domains[v]:
                break
    visits = [0]
    for level in (4, 3, 2, 1):
        try:
            hit = find(domains.copy(), joins, level, visits, cap)
        except TimeoutError:
            return {"level": -1, "nodes": visits[0]}
        if hit:
            report = lib.materialize(
                hit, [e.pick(hit) for e in joins], truth, mode, level
            )
            return {"level": level, "nodes": visits[0], "witness": report}
    return {"level": 0, "nodes": visits[0]}


def analyze(lib, target):
    truth = rings(target, False), rings(target, True)
    out = {k: solve(lib, target, truth, k) for k in ("identity", "exact", "sewn")}
    scores = [r["level"] for r in out.values() if r["level"] >= 0]
    if scores != sorted(scores):
        raise ValueError("Non-nested results")
    return out
