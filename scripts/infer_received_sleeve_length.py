"""Infer a missing left sleeve length from a received native flat pattern."""

from copy import deepcopy
from itertools import pairwise

import numpy as np
from archived_sleeve_ratio import joins
from estimate_cap_fullness_from_surface import draft_design
from fit_whole_sleeve_opening import opening
from register_paired_sleeve_bodies import load_yaml
from replay_native_gather_edits import topology
from score_repair_geometry import samples

from sewable.core.pattern import load_garmentcode


def fit_length(receipt, inferred, body, gid):
    leaf = inferred["left"]["sleeve"]["length"]
    if "v" in leaf:
        raise ValueError("Current length must be absent")
    lo, hi = leaf["range"]
    if not np.isfinite([lo, hi]).all() or not lo < hi:
        raise ValueError("Invalid sleeve length range")
    target = load_garmentcode(receipt, derive_flip=False)
    typ = topology(target)
    obs = samples(target).ravel()
    probes = {}

    def probe(v):
        v = float(v)
        if v not in probes:
            d = deepcopy(inferred)
            d["left"]["sleeve"]["length"]["v"] = v
            raw = draft_design(gid, body.parent, d, body_file=body)
            pat = load_garmentcode(raw, derive_flip=False)
            probes[v] = samples(pat).ravel() if topology(pat) == typ else None

    def distance(vector):
        delta = vector - obs
        return float(delta @ delta / len(obs))

    def best():
        return min((distance(x), v) for v, x in probes.items() if x is not None)[1]

    for v in np.linspace(lo, hi, 5):
        probe(v)
    if all(x is None for x in probes.values()):
        return None, {"drafts": len(probes)}
    for iteration in range(2):
        proposals = []
        for left, right in pairwise(sorted(probes)):
            a, b = probes[left], probes[right]
            if a is None or b is None:
                continue
            delta = b - a
            norm = delta @ delta
            t = float(np.clip((obs - a) @ delta / norm, 0, 1)) if norm > 1e-14 else 0.5
            proposals.append((distance(a + t * delta), left + t * (right - left)))
        if not proposals:
            break
        probe(min(proposals)[1])
        if iteration == 0:
            ranked = sorted(probes)
            k = ranked.index(best())
            for neighbor in (k - 1, k + 1):
                if 0 <= neighbor < len(ranked):
                    probe((ranked[k] + ranked[neighbor]) / 2)
    value = best()
    z = probes[value]
    # The interval only spans verified adjacent probes sharing this flat outline.
    # A matching pair alone cannot certify the unsampled interior.
    grid = sorted(probes)
    left = right = grid.index(value)

    def equal(i):
        w = probes[grid[i]]
        return w is not None and np.max(np.abs(w - z)) <= 1e-6

    while left and equal(left - 1):
        left -= 1
    while right + 1 < len(grid) and equal(right + 1):
        right += 1
    return value, {
        "drafts": len(probes),
        "sampled_plateau_lo": grid[left],
        "sampled_plateau_hi": grid[right],
        "fit_rms_mm": distance(z) ** 0.5,
    }


def ruler_length(receipt, inferred, body):
    leaf = inferred["left"]["sleeve"]["length"]
    if "v" in leaf:
        raise ValueError("Current length must be absent")
    lo, hi = leaf["range"]
    pat = load_garmentcode(receipt, derive_flip=False)
    _, caps = joins(pat)
    torso = {t[0] for _, t in caps.values()}
    arm = 10 * load_yaml(body)["body"]["arm_length"]
    exact = []
    constrained = False
    for (side, _), (s, _) in caps.items():
        if side != "left":
            continue
        reading = opening(pat, s[0], torso, arm)
        if reading is None:
            continue
        if reading["clamped"]:
            hi = min(hi, reading["fraction"])
            constrained = True
        else:
            exact.append(reading["fraction"])
    if lo > hi or not (exact or constrained):
        return None
    return float(np.clip(np.median(exact) if exact else (lo + hi) / 2, lo, hi))
