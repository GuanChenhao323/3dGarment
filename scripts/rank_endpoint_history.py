"""Rank the same guarded endpoint moves by locally observed seam-length evidence."""

import math
from collections import defaultdict

from repair_frozen_seam_memory import repair
from repair_single_endpoint import guarded_proposal
from test_frozen_seam_memory import H, signed_factor
from test_seam_memory_routing import options

ARMS = ("untouched", "fixed", "four_guarded", "current_labels", "target_mark",
        "all_marks", "all_full")


def declared_interval(key, op):
    if not op:
        return None
    if op[0] == "seam_equal":
        return (0., 0.)
    if op[0] == "gather":
        z = signed_factor(key, op)
        return (z, z) if z is not None else None
    if op[0] == "ease":
        end = math.log2(1 + op[3]) * (1 if tuple(op[1]) == key[0] else -1)
        return min(0., end), max(0., end)
    return None


def interval_cost(z, bounds):
    return 0. if bounds is None else max(0., bounds[0] - z, z - bounds[1])


def bounds_for_marks(sizes, raw, marks):
    intervals = {}
    for k, (a, b) in sizes.items():
        if marks[k] == 7:
            continue
        op = raw.get(k, (None, False))[0]
        bounds = declared_interval(k, op)
        seed = bounds[0] if bounds and bounds[0] == bounds[1] else math.log2(a / b)
        j = marks[k] + 7 * math.floor((seed / H - marks[k]) / 7 + 0.5)
        intervals[k] = (j - 0.5) * H, (j + 0.5) * H
    return intervals


def rank_repairs(pattern, arms, source):
    decisions = arms["geometry_mod"]
    labels = {k: [op] for k, (op, flag) in decisions.items()}
    choices = options(pattern, decisions)
    groups = sorted(choices, key=lambda g: min(e[4] for e in g[2]))
    patterns = dict(fixed=repair(pattern, decisions),
                    four_guarded=guarded_proposal(pattern, [(k, e) for k, _, e in choices], labels, False)[0])
    if not groups:
        patterns.update(dict.fromkeys(ARMS[3:], pattern))
        return patterns
    sizes, incident = {}, defaultdict(set)
    for k in source:
        a, b = [pattern.edge(r).length() for r in k]
        if min(a, b) <= 1e-8:
            continue
        sizes[k] = a, b
        for name, idx in k:
            for vertex in pattern.panels[name].endpoints[idx]:
                incident[name, vertex].add(k)
    marks = bounds_for_marks(sizes, arms["v2"], {k: record[0] for k, record in source.items()})
    bounds = dict(current_labels={k: declared_interval(k, op) for k, (op, _) in arms["v2"].items()},
                  target_mark=marks, all_marks=marks,
                  all_full={k: (r[3], r[3]) for k, r in source.items() if r[3] is not None})
    ranked = {arm: [] for arm in bounds}
    trial = pattern.copy()
    for group_idx, (target, _, candidates) in enumerate(groups):
        gains = {arm: [] for arm in bounds}
        for edge in candidates:
            name, vertex, _, delta, motion, _ = edge
            panel = trial.panels[name]
            start = panel.vertices[vertex].copy()
            panel.vertices[vertex] = start + delta
            panel.sync_edges()
            scores = dict.fromkeys(bounds, 0.)
            for key in incident[name, vertex]:
                la, lb = sizes[key]
                a, b = [trial.edge(r).length() for r in key]
                if min(a, b) <= 1e-8:
                    continue
                old, new = math.log2(la / lb), math.log2(a / b)
                weight = math.log(2) * min(la, lb)
                for arm, ranges in bounds.items():
                    if arm != "target_mark" or key == target:
                        interval = ranges.get(key)
                        scores[arm] += weight * (interval_cost(old, interval) - interval_cost(new, interval))
            panel.vertices[vertex] = start
            panel.sync_edges()
            for arm, score in scores.items():
                gains[arm].append((score, motion, edge))
        for arm, results in gains.items():
            preferred = sorted(results, key=lambda r: (-round(r[0], 9), r[1]))
            # Disjoint priority intervals retain the same target order in every arm.
            ranked[arm].append((target, [(*edge[:5], -float(group_idx) - i / (1 + len(preferred)))
                                         for i, (_, _, edge) in enumerate(preferred)]))
    for arm, groups in ranked.items():
        patterns[arm] = guarded_proposal(pattern, groups, labels, False)[0]
    return patterns
