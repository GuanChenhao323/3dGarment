"""Audit duplicate panel assignments without changing any published outcome."""

import argparse
import itertools
import math
from collections import Counter
from pathlib import Path

import numpy as np
from predict_stitch_program import digest, read
from scipy.optimize import linear_sum_assignment
from score_stitch_program import parse_output, reference
from seam_fragments import signature

from experiments.structure import grade_count_transfer as parent
from experiments.structure import height_common_maps as prior
from sewable.eval import metrics
from sewable.gen.stitch_program import compact

store = parent.store
SPEC = Path("docs/height-target-order.md")
STUDY = "height_target_order"
ARCHIVES = {
    parent.STUDY: "e73183149fdf3a1d5aba68c3817165c3cf6ada9acc48e64825b7d0b73d2ec34e",
    prior.STUDY: "bc3170d241661a4665bd85d1efd5ad874711c2bd12bf6e21c6939666148dd68d",
    "height_grade": parent.base.STRUCTURE,
    parent.base.STUDY: parent.CONTROL,
    **parent.pred.INPUTS,
}
BINS = ("under", "over", "graph", "order", "free", "exact")


def classify(top, reason):
    a, b = top["pred"], top["target"]
    if (reason == "count") != (a != b) or bool(top["incidence"]) != (
        reason == "possible"
    ):
        raise ValueError("Different multigraph feasibility")
    if a != b:
        return "under" if a < b else "over"
    if reason == "graph":
        return "graph"
    if not top["oriented"]:
        return "order"
    return "exact" if top["exact"] else "free"


def assignments(cost, duplicates):
    if not np.isfinite(cost).all():
        raise ValueError("Non-finite panel costs")
    _n, m = cost.shape

    def solve(reverse):
        i, j = linear_sum_assignment(cost[:, ::-1] if reverse else cost)
        return tuple(
            zip(i.tolist(), (m - 1 - j if reverse else j).tolist(), strict=True)
        )

    def total(pairs):
        return math.fsum(float(cost[i, j]) for i, j in pairs)

    original = solve(False)
    other = solve(True)
    best = total(original)
    if not math.isclose(total(other), best, abs_tol=1e-9, rel_tol=1e-12):
        raise ValueError("Order changed optimum")
    swaps = []
    for a, b in duplicates:
        pairs = tuple((i, b if j == a else a if j == b else j) for i, j in original)
        if math.isclose(total(pairs), best, abs_tol=1e-9, rel_tol=1e-12):
            swaps.append(pairs)
    return original, other, swaps


def incidence(stitches, rename):
    return Counter(
        tuple(sorted((rename.get(s.a[0], ""), rename.get(s.b[0], ""))))
        for s in stitches
    )


def check(a, b, src, dst, cost, duplicates):
    reference_edges = {frozenset((tuple(s.a), tuple(s.b))) for s in b.stitches}
    target = incidence(b.stitches, {k: k for k in b.panels})
    cache = {}

    def match(pairs):
        rename = {src[i].name: dst[j].name for i, j in pairs}
        edges = {}
        for i, j in pairs:
            x, y = src[i].name, dst[j].name
            if (x, y) not in cache:
                cache[x, y] = metrics.match_edges(a.panels[x], b.panels[y])
            edges.update({(x, k): (y, v) for k, v in cache[x, y].items()})
        hits = []
        for s in a.stitches:
            mapped = tuple(edges.get(tuple(k)) for k in (s.a, s.b))
            hits.append(mapped if frozenset(mapped) in reference_edges else None)
        n = sum(x is not None for x in hits)
        graph = incidence(a.stitches, rename) == target
        full = 0 < n == len(a.stitches) == len(b.stitches)
        if full and not graph:
            raise ValueError("Missing graph")
        return hits, n, graph, full

    original, reverse, swaps = assignments(cost, duplicates)
    hits, n, graph, full = match(original)
    r = match(reverse) if reverse != original else (hits, n, graph, full)
    choices = [match(p) for p in set(swaps)]
    return {
        "matched": n,
        "mapping": hits,
        "panels": int(graph),
        "complete": int(full),
        "reversed": int(reverse != original),
        "changed": int(r[0] != hits),
        "gain": int(r[3] and not full),
        "loss": int(full and not r[3]),
        "swaps": len(swaps),
        "swap_changed": int(any(t[0] != hits for t in choices)),
        "swap_gain": int(not full and any(t[3] for t in choices)),
        "swap_loss": int(full and any(not t[3] for t in choices)),
    }


def evaluate(items, sig, ref):
    current, history, grade, baseline, plans, raw = items
    key = parent.pred.drawing.STUDY
    if (
        any(r["input"][key] != sig[key] for r in (current, history, baseline))
        or current["input"]["height_grade"] != sig["height_grade"]
        or current["input"][parent.base.STUDY] != sig[parent.base.STUDY]
        or grade["input"][0] != sig["height_draw"]
        or current["group"] != history["group"]
    ):
        raise ValueError("Archive mismatch")
    _, entry = parent.pred.source([plans, raw], sig)
    p = parse_output(compact(entry["drawing"]["geometry"]), "geometry")[0]
    gt, _ = reference(ref)
    top = grade["outputs"]["height"]
    if len(p.stitches) != top["pred"] or len(gt.stitches) != top["target"]:
        raise ValueError("Different stitches")
    src, dst = [metrics._geoms(pattern, 2.0, "centroid") for pattern in (p, gt)]
    selfcost = np.zeros((len(dst), len(dst)))
    for i, j in itertools.combinations(range(len(dst)), 2):
        selfcost[i, j] = selfcost[j, i] = metrics.chamfer_2d(
            dst[i].samples, dst[j].samples
        )
    duplicates = [
        (i, j)
        for i, j in itertools.combinations(range(len(dst)), 2)
        if selfcost[i, j] == 0
    ]
    cost = np.array(
        [[metrics.chamfer_2d(x.samples, y.samples) for y in dst] for x in src]
    )
    control = check(gt, gt, dst, dst, selfcost, duplicates)
    result = check(p, gt, src, dst, cost, duplicates)
    first = baseline["proof"][raw["owners"]["height"]]["initial"]["correspondence"]
    if compact(result.pop("mapping")) != compact([x["gt"] for x in first]) or any(
        result[k] != current["scores"]["raw"][k] for k in ("matched", "complete")
    ):
        raise ValueError("Original match drift")
    control.pop("mapping")
    return {
        **{k: current[k] for k in ("group", "unseen", "novel")},
        "category": classify(top, history["reason"]),
        "duplicates": len(duplicates),
        "reference": control,
        "height": result,
    }


def tables(rows):
    parts = []
    probes = []
    for g, n in prior.SUPPORT.items():
        pop = [r for r in rows if g == "all" or r[g]]
        if len(pop) != n:
            raise ValueError("Wrong cohort")
        for category in BINS:
            seq = [r["height"] for r in pop if r["category"] == category]
            parts.append(
                {
                    "group": g,
                    "category": category,
                    "n": len(seq),
                    "panel_fail": sum(not r["panels"] for r in seq),
                    "edge_fail": sum(r["panels"] - r["complete"] for r in seq),
                    "complete": sum(r["complete"] for r in seq),
                }
            )
        for subset in ("all", "signed_miss"):
            selected = [
                r
                for r in pop
                if subset == "all"
                or (r["category"] in ("free", "exact") and not r["height"]["complete"])
            ]
            for side in ("reference", "height"):
                seq = [r[side] for r in selected]
                fields = (
                    "complete",
                    "reversed",
                    "changed",
                    "gain",
                    "loss",
                    "swaps",
                    "swap_changed",
                    "swap_gain",
                    "swap_loss",
                )
                probes.append(
                    {
                        "group": g,
                        "subset": subset,
                        "side": side,
                        "n": len(seq),
                        "duplicates": sum(r["duplicates"] > 0 for r in selected),
                        **{k: sum(r[k] for r in seq) for k in fields},
                        "any_gain": sum(r["gain"] or r["swap_gain"] for r in seq),
                        "any_loss": sum(r["loss"] or r["swap_loss"] for r in seq),
                    }
                )
    return {"height_target_stages.csv": parts, "height_target_controls.csv": probes}


def run(root, paired, refs, full, published):
    cfg = read(root / parent.STUDY / "protocol.json")
    if cfg["paired"] != digest(paired / "paired.json") or cfg["refs"] != digest(refs):
        raise ValueError("Unverified sources")
    tag = {
        "code": digest(Path(__file__)),
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "refs": cfg["refs"],
        "modules": [
            digest(Path(q.__file__))
            for q in (parent, parent.pred, store, prior, metrics)
        ],
        "helpers": signature(("score_stitch_program", "score_coupled_images")),
    }
    if full:
        store.old.base.check(root / STUDY, "first")
    pop = store.old.cohort(paired, refs)
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        parser.add_argument(k, type=Path)
    for k in ("full", "published"):
        parser.add_argument("--" + k, action="store_true")
    run(**vars(parser.parse_args()))
