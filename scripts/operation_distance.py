"""Minimum number of bundle changes under a single order- and flip-preserving assignment."""

import math
from collections import defaultdict

import numpy as np
from audit_ordered_amounts import interval, level
from audit_ordered_bundles import rooted
from audit_ordered_instructions import annotated, match, quality, rings
from audit_switch_readers import READERS
from predict_bundle_axis import code
from scipy.optimize import linear_sum_assignment

POLICIES = (*READERS, "mix")
INF = 10**9


def mark(op):
    return (
        ("seam_equal", False, None, None)
        if op == 0
        else (op[0], op[1] == 0, op[2], None)
    )


def replacement(entries):
    """Return complete commands in input slot order, or None when no common scalar exists."""
    z = level(entries)
    if z < 6:
        return None
    if z == 7:
        return [op for (_, op, _, _), _ in entries]
    lo, hi = -math.inf, math.inf
    for (_, _, l, r), q in entries:
        if l < r:
            a, b = interval(q)
            lo = max(lo, l, a)
            hi = min(hi, r, b)
    if not math.isfinite(lo + hi) or hi < lo:
        raise ValueError("Invalid interval")
    log = math.log((lo + hi) / 2)
    ops = [code(t, log) if l < r else op for (t, op, l, r), _ in entries]
    if any(quality(mark(p), q) != 4 for p, (_, q) in zip(ops, entries, strict=True)):
        raise ValueError("Witness failed physical tolerance")
    return ops


def assigned(rows, n):
    """Optimize a sum, returning a single bijection for the whole objective."""
    c = np.full((n, n), INF, dtype=np.int64)
    take = {}
    for (i, j), pair in rows.items():
        c[i, j] = pair[0]
        take[i, j] = pair[1]
    u, v = linear_sum_assignment(c)
    if (c[u, v] >= INF).any():
        return None
    return int(c[u, v].sum()), [take[int(i), int(j)] for i, j in zip(u, v, strict=True)]


def mappings(src, dst, groups, bank, options, codes):
    for i, a in enumerate(src):
        root = min(a, key=lambda x: sum(y[2] == a[x][2] for y in a.values()))
        local = {h: g for h, g in groups.items() if g[0][0] in a}
        for j, b in enumerate(dst):
            if len(a) != len(b):
                continue
            for v in b:
                if a[root][2] != b[v][2]:
                    continue
                mapping = rooted(a, b, root, v)
                if mapping is None:
                    continue
                details = []
                for h, g in local.items():
                    target = [b[mapping[x]][3] for x, _, _ in g]
                    indices = [p for _, _, p in g]
                    for slot in range(len(bank[h])):
                        entries = [
                            (options[h, slot][t], q)
                            for (_, t, _), q in zip(g, target, strict=True)
                        ]
                        fix = replacement(entries)
                        if fix is not None:
                            break
                    else:
                        break
                    score = [
                        min(
                            quality(mark(codes[k][p]), q)
                            for p, q in zip(indices, target, strict=True)
                        )
                        for k in READERS
                    ]
                    details.append(
                        (h, slot, indices, fix, score + [max(score)], target)
                    )
                else:
                    yield (i, j), ([i, j, list(root), list(v)], details)


def distances(data, slots, codes, target, m, options):
    groups = defaultdict(list)
    for p, ((x, _, _), (h, _, t)) in enumerate(zip(data[1], slots, strict=True)):
        groups[h].append((x, t, p))
    src = rings(annotated(data, ops=codes["original"]), True)
    if not groups or len(src) != len(target):
        raise ValueError("Unexpected proposal")
    scale = len(groups) + 1
    cells = [{} for _ in range(len(POLICIES) * 2)]
    for key, payload in mappings(src, target, groups, m["bank"], options, codes):
        counts = np.zeros((2, len(POLICIES)), dtype=int)
        for _, _, _, _, quality_list, _ in payload[1]:
            q = np.array(quality_list)
            counts[0] += q < 3
            counts[1] += q < 4
        values = np.r_[counts[0] * scale + counts[1], counts[1] * scale + counts[0]]
        for cell, val in zip(cells, values, strict=True):
            if key not in cell or cell[key][0] > val:
                cell[key] = (int(val), payload)
    out = {}
    seen = set()
    for ix, cell in enumerate(cells):
        sol = assigned(cell, len(src))
        if sol is None:
            if ix:
                raise ValueError("Feasibility depends on reader")
            return None
        total, parts = sol
        p = ix % len(POLICIES)
        k = POLICIES[p]
        primary, secondary = divmod(total, scale)
        role, full = (
            (primary, secondary) if ix < len(POLICIES) else (secondary, primary)
        )
        ops = [None] * len(slots)
        changes = []
        mixed = []
        for _, detail in parts:
            for h, j, indices, fix, q, truth in detail:
                r = READERS[q.index(q[p])] if k == "mix" else k
                if k == "mix":
                    mixed.append([h, r])
                new = fix if q[p] < 4 else [codes[r][idx] for idx in indices]
                if q[p] < 4:
                    changes.append([h, j, q[p], new])
                for pos, z, t in zip(indices, new, truth, strict=True):
                    if ops[pos] is not None or quality(mark(z), t) != 4:
                        raise ValueError("Wrong repaired command")
                    ops[pos] = z
        if (
            None in ops
            or len(changes) != full
            or sum(t[2] < 3 for t in changes) != role
        ):
            raise ValueError("Inconsistent distance")
        key = str(ops)
        if key not in seen:
            if match(rings(annotated(data, ops=ops), True), target) != 4:
                raise ValueError("Independent replay failed")
            seen.add(key)
        out.setdefault(k, {})["role" if ix < len(POLICIES) else "full"] = {
            "role": role,
            "full": full,
            "changes": changes,
            "roots": [s[0] for s in parts],
            "mixed": mixed,
        }
    return out
