"""Fit one- versus two-factor sleeve models from directed program supervision and noisy lengths."""

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

import numpy as np
from calibrate_seam_residuals import relations
from compare_visible_repairs import pair
from infer_shared_construction_factors import oriented_lengths
from prepare_recovered_drapes import record_json
from sewable.core.constraints import GATHER_MIN


def fit_noise(values):
    x = np.asarray(values, float)
    center = float(np.median(x))
    e = np.abs(x - center)
    b = np.maximum([np.median(e), np.quantile(e, 0.9)], 0.0005)
    w = np.array([0.75, 0.25])
    for _ in range(50):
        prob = w * np.exp(-e[:, None] / b) / b
        post = prob / np.maximum(prob.sum(axis=1, keepdims=True), 1e-300)
        mass = np.maximum(post.sum(axis=0), 1e-9)
        b = np.maximum((post * e[:, None]).sum(axis=0) / mass, 0.0005)
        w = mass / mass.sum()
    return {"center": center, "scales": b.tolist(), "weights": w.tolist()}


def fit(a):
    from transfer_sleeve_witnesses import cap_edges

    designs = set()
    ratios = []
    errors = [[] for _ in range(3)]
    digests = [hashlib.sha256() for _ in errors]
    shared = 0
    with a.clean.open("rb") as c, a.sparse.open("rb") as s, a.broad.open("rb") as b:
        for lines in islice(zip(c, s, b, strict=True), a.limit):
            for digest, line in zip(digests, lines):
                digest.update(line)
            rows = [json.loads(line) for line in lines]
            head = rows[0]
            rid = head["id"]
            design = head["design_id"]
            if any(
                r["id"] != rid or r["design_id"] != design or r["split"] != "train"
                for r in rows
            ):
                raise ValueError("Different paired training examples")
            if design in designs or "__default_body__" not in rid:
                continue
            if any(r["messages"][-1] != head["messages"][-1] for r in rows):
                raise ValueError("Different reference programs")
            geos = [json.loads(r["geometry_text"]) for r in rows]
            group = cap_edges(geos[0])
            if not group:
                continue
            if any(cap_edges(g) != group for g in geos[1:]):
                raise ValueError("Different cap layout")
            cs = relations(head["messages"][-1]["content"][0]["text"])
            coeff = []
            for e in group.values():
                matches = cs.get(pair(*e), [])
                if len(matches) != 1 or matches[0][:3] != [
                    "gather",
                    list(e[0]),
                    list(e[1]),
                ]:
                    break
                coeff.append(matches[0][3])
            if len(coeff) != 4 or coeff[0] != coeff[1] or coeff[2] != coeff[3]:
                continue
            obs = []
            for g in geos:
                sizes = oriented_lengths(g)
                if any(min(sizes[e]) <= 0 for e in group.values()):
                    break
                obs.append([sizes[e][0] / sizes[e][1] for e in group.values()])
            if len(obs) != 3:
                continue
            designs.add(design)
            shared += coeff[0] == coeff[2]
            ratios.extend((coeff[0], coeff[2]))
            for vals, bucket in zip(obs, errors):
                bucket.extend(np.log(vals) - np.log(coeff))
    if len(designs) < 10:
        raise ValueError("Insufficient directed sleeve training designs")
    logs = np.log(ratios)
    grid = np.linspace(np.log(1 + GATHER_MIN), max(logs) + 0.05, 512)
    bandwidth = max(2 * (grid[1] - grid[0]), 1.06 * np.std(logs) * len(logs) ** (-0.2))
    prior = np.exp(-0.5 * ((grid[:, None] - logs) / bandwidth) ** 2).sum(axis=1) + 1e-12
    record_json(
        a.out,
        {
            "designs": sorted(designs),
            "shared": int(shared),
            "p_shared": (shared + 1) / (len(designs) + 2),
            "grid": grid.tolist(),
            "prior": (prior / prior.sum()).tolist(),
            "noise": [fit_noise(v) for v in errors],
            "prefix_sha256": [d.hexdigest() for d in digests],
            "limit": a.limit,
            "source": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
    )


def factor_densities(observed, target_index, fit, *, omit_target=False):
    grid = np.array(fit["grid"])
    prior = np.array(fit["prior"])
    shared = np.zeros_like(grid)
    separate = np.zeros_like(grid)
    side = 0 if target_index < 2 else 1
    for regime in fit["noise"]:
        delta = np.abs(np.log(observed)[:, None] - grid - regime["center"])
        likelihood = sum(
            w * np.exp(-delta / b) / (2 * b)
            for w, b in zip(regime["weights"], regime["scales"])
        )
        if omit_target:
            likelihood[target_index] = 1.0
        left = likelihood[0] * likelihood[1]
        right = likelihood[2] * likelihood[3]
        shared += prior * left * right
        local, other = (left, right) if side == 0 else (right, left)
        separate += prior * local * np.dot(prior, other)
    prob = fit["p_shared"]
    mixed = prob * shared + (1 - prob) * separate
    return grid, shared, separate, mixed


def posterior_factors(observed, target_index, fit, *, omit_target=False):
    grid, shared, separate, mixed = factor_densities(
        observed, target_index, fit, omit_target=omit_target
    )
    prob = fit["p_shared"]

    def median(density):
        total = density.sum()
        if total <= 0 or not np.isfinite(total):
            raise ValueError("Degenerate sleeve posterior")
        return round(
            float(np.exp(grid[np.searchsorted(np.cumsum(density), total / 2)])), 4
        )

    return {
        "shared_model": median(shared),
        "separate_model": median(separate),
        "mixture_model": median(mixed),
    }, float((1 - prob) * separate.sum() / mixed.sum())


OMITTED_ARMS = ("omitted_shared", "omitted_separate", "omitted_mixture")


def omitted_factors(observed, index, fit):
    factors, probability = posterior_factors(observed, index, fit, omit_target=True)
    return {
        key: factors[arm]
        for key, arm in zip(
            OMITTED_ARMS, ("shared_model", "separate_model", "mixture_model")
        )
    }, probability


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("clean", "sparse", "broad", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--limit", type=int, default=16000)
    fit(p.parse_args())
