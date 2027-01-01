"""Emit mirror-linked drawings from Coupled outputs without development labels."""

import argparse
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read
from score_anonymous_beam import shape
from score_stitch_program import parse_output

from experiments.structure import draw_panel_swap as source
from experiments.structure import fit_reflection as fit
from sewable.gen.stitch_program import compact

STUDY = "reflected_vertices"
FIT = "de827970f2f42a290885bd0f69971c0a4ddc6201a0f436bc27a38fc539b85744"
MODES = ("learned", "near")
F = np.array([-1.0, 1.0])


def reflect(v):
    return (v - v.mean(axis=0))[-np.arange(len(v))] * F


def correction(x, y):
    d = (reflect(y) - (x - x.mean(axis=0))) / 2
    delta = np.max(np.abs(d).sum(1))
    if delta > 10:
        d *= 10 / delta
    return x + d, y - d[-np.arange(len(d))] * F


def disjoint(candidates):
    used = set()
    for _, i, j in sorted(candidates):
        if i not in used and j not in used:
            used.update((i, j))
            yield i, j


def links(panels, slots, lookup):
    policy = []
    distance = []
    skipped = 0
    points = [np.array(p["verts"], float) for p in panels]
    eligible = [all(e[0] not in ("arc", "a") for e in p["edges"]) for p in panels]
    for i, j in combinations(range(len(points)), 2):
        x, y = points[i], points[j]
        if len(x) != len(y):
            continue
        k = (*sorted((slots[i], slots[j])), len(x))
        if not (eligible[i] and eligible[j]):
            skipped += int(k in lookup)
            continue
        if k in lookup:
            policy.append((lookup[k], i, j))
        d = reflect(y) - (x - x.mean(0))
        distance.append((float(np.mean(d * d)), i, j))
    learned = list(disjoint(policy))
    budget = Counter(len(points[i]) for i, _ in learned)
    near = []
    for i, j in disjoint(distance):
        n = len(points[i])
        if budget[n] > 0:
            budget[n] -= 1
            near.append((i, j))
    if any(budget.values()):
        raise ValueError("Different count budget")
    return points, skipped, {"learned": learned, "near": near}


def alter(d, points, pairs):
    obj = d["geometry"]
    panels = list(obj["panels"])
    peak = 0
    clipped = 0
    for i, j in pairs:
        x, y = points[i], points[j]
        a, b = correction(x, y)
        motion = max(float(np.max(np.abs(u - v).sum(1))) for u, v in ((a, x), (b, y)))
        clipped += int(motion >= 10 - 1e-8)
        peak = max(peak, motion)
        for k, z in ((i, a), (j, b)):
            panels[k] = {**panels[k], "verts": z.tolist()}
    if peak > 10.000001:
        raise ValueError("Exceeded drawing budget")
    new = {**obj, "panels": panels}
    drawing = {**d, "geometry": new}
    if pairs:
        try:
            parse_output(compact(new), "geometry")
        except (ValueError, ArithmeticError) as exc:
            drawing = {"status": "generation_rejected", "reason": type(exc).__name__}
    return {
        "drawing": drawing,
        "links": [[panels[i]["name"], panels[j]["name"]] for i, j in pairs],
        "peak_um": round(1000 * peak),
        "capped": clipped,
    }


def generate(items, sig, lookup):
    corner, height = items
    orig = source.entry(corner, "coupled_image")
    d = orig["drawing"]
    p = height["plans"]["height"]
    obj = d["geometry"]
    panels = obj["panels"]
    sizes, _ = shape(p["actions"])
    slots = dict(zip(sizes, p["slots"], strict=True))
    if (
        corner["input"]["height_draw"] != sig["height_draw"]
        or p["operations"] != orig["rules"]["image"]
        or obj["stitches"] != p["stitches"]
        or {q["name"]: len(q["verts"]) for q in panels} != sizes
    ):
        raise ValueError("Height plan changed")
    points, skipped, options = links(panels, [slots[q["name"]] for q in panels], lookup)
    return {
        "skipped": skipped,
        "slots": slots,
        "drawings": {m: alter(d, points, options[m]) for m in MODES},
    }


def run(root, full, published):
    path = root / fit.STUDY / "all.json"
    if digest(path) != FIT:
        raise ValueError("Changed training labels")
    data = read(path)
    if data["code"] != digest(Path(fit.__file__)) or data["spec"] != digest(fit.SPEC):
        raise ValueError("Training provenance changed")
    lookup = {(a, b, n): (-Fraction(y, k), -k) for a, b, n, y, k in data["rules"]}
    tag = {
        "code": digest(Path(__file__)),
        "fit": FIT,
        "spec": data["spec"],
        "archives": source.ARCHIVES,
    }
    source.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(items, sig, lookup),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
