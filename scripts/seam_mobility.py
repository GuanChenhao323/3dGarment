"""Assign a lower displacement cost to controls touching an unusually imbalanced seam."""

import hashlib
from collections import defaultdict

import numpy as np
from calibrate_seam_residuals import lengths, residual
from compare_visible_repairs import SEAMS, pair


def suggested_controls(problem, record, method, bands):
    index = problem.vidx
    flagged = np.zeros(index.n_slots, dtype=bool)
    observed = lengths(record)
    flagged_seams = set()
    for c in problem.solver_cs:
        if c.type not in SEAMS:
            continue
        a, b = c.args["a"], c.args["b"]
        key = pair(a, b)
        if key not in observed:
            continue
        declaration = [c.type, a, b]
        if c.type == "ease":
            declaration.append(c.args["r_max"])
        if c.type == "gather":
            declaration.append(c.args["r"])
        bucket, value = residual(key, observed[key], declaration)
        lo, hi = bands.get(bucket, (0.0, 0.0)) if method != "nominal" else (0.0, 0.0)
        if max(-value - lo, value - hi) <= 1.0:
            continue
        flagged_seams.add(key)
        for panel, edge in key:
            flagged[index.edge_slots(panel, edge)] = True
    if method == "permuted":
        groups = defaultdict(list)
        for i, slot in enumerate(index.slots):
            groups[slot[:2]].append(i)
        seed = int.from_bytes(hashlib.sha256(record["id"].encode()).digest()[:8], "big")
        rng = np.random.default_rng(seed)
        for group in groups.values():
            flagged[group] = rng.permutation(flagged[group])
    weights = np.where(flagged, 0.25, 1.0)
    weights /= weights.mean()
    return weights, flagged, len(flagged_seams)
