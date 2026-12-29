"""Factor the panel matching outline without changing generated edges or awarding passes."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from sewable.eval import metrics
from sewable.gen.stitch_program import compact

SPEC = Path("docs/outline-factors.md")
STUDY = "outline_factors"
ARCHIVES = {
    "novel_realization": "bee909ba7101b958e50aac5410d4534a0978009c45591a7e4c2a61e9ed3a5ce6",
    "novel_panel_slots": "3da7bb7b28a30de75753df6d827ad4346a614237515d2cba35735587cdb1b3f5",
}
MODES = (
    "original",
    "size",
    "aspect",
    "size_aspect",
    "shape",
    "size_shape",
    "aspect_shape",
    "size_aspect_shape",
    "common",
    "free",
)


def factors(poly):
    dim = np.ptp(poly, axis=0)
    if dim.shape != (2,) or not np.isfinite(poly).all() or dim.min() <= 0:
        raise ValueError("Degenerate box")
    s = float(np.prod(dim) ** 0.5)
    return s, dim / s, poly / dim


def swap(p, q, f, common, mode):
    if mode not in MODES:
        raise ValueError("Invalid factor")
    if mode == "original":
        return p
    if mode == "size_aspect_shape":
        return q
    if mode == "common":
        return p * common
    a = factors(p)
    b = factors(f if mode == "free" else q)
    mask = ("size_aspect" if mode == "free" else mode).split("_")
    s, v, t = (
        b[i] if k in mask else a[i] for i, k in enumerate(("size", "aspect", "shape"))
    )
    return t * (v * s)


def drawing(source, batch, arm):
    d = batch["drawings"][batch["owners"][arm]]["drawing"]
    if d["status"] != "ok":
        raise ValueError("Unexpected rejection")
    return source.parse_output(compact(d["geometry"]), "geometry")[0]


def evaluate(items, sig, ref):
    from experiments.structure import novel_realization as src

    row, old = items
    if old["input"][src.STUDY] != sig[src.STUDY] or old["novel"] != row["novel"]:
        raise ValueError("Different source")
    if not old["novel"]:
        return {"novel": 0}
    p = drawing(src, row["generated"], "coupled_declared")
    free = drawing(src, row["generated"], "free_declared")
    gt = src.audit.reference(ref)[0]
    g, t, c = src.supplied(ref)
    if row["actions"] != t or row["generated"]["rules"]["declared"] != c:
        raise ValueError("Unknown addresses")
    slots = {
        a["name"]: b["name"]
        for a, b in zip(
            g["panels"], json.loads(ref["geometry_text"])["panels"], strict=True
        )
    }
    gp, gf, gg = [
        {z.name: z for z in metrics._geoms(obj, 2.0, "centroid")}
        for obj in (p, free, gt)
    ]
    if (
        sorted(gp) != sorted(gf)
        or set(gp) != set(slots)
        or set(gg) != set(slots.values())
    ):
        raise ValueError("Panel count")
    triples = [(v.poly, gg[slots[k]].poly, gf[k].poly) for k, v in gp.items()]
    common = float(
        np.exp(np.mean([np.log(factors(b)[0] / factors(a)[0]) for a, b, _ in triples]))
    )
    costs = {}
    seen = {}
    results = {}
    names = list(gp)
    targets = list(gg)
    for mode in MODES:
        samples = [
            metrics.resample_closed(swap(a, b, f, common, mode), 2.0)
            for a, b, f in triples
        ]
        cost = np.array(
            [[metrics.chamfer_2d(x, y.samples) for y in gg.values()] for x in samples]
        )
        r, c = linear_sum_assignment(cost)
        pairs = [
            (names[i], targets[j], float(cost[i, j])) for i, j in zip(r, c, strict=True)
        ]
        key = tuple(c)
        if key not in seen:
            seen[key] = metrics.stitch_f1(p, gt, matching={"pairs": pairs})["tp"]
        hits = seen[key]
        own = sum(cost[i, targets.index(slots[k])] for i, k in enumerate(names))
        if mode == "original":
            baseline = old["result"]["shape"]
            if [list(v) for v in pairs] != baseline["pairs"] or hits != baseline[
                "hits"
            ]:
                raise ValueError("Assignment replay")
        costs[mode] = [list(v) for v in pairs]
        results[mode] = {
            "hits": hits,
            "complete": int(hits == old["seams"]),
            "shifted": sum(slots[k] != t for k, t, _ in pairs),
            "intended_um": round(1000 * own),
        }
    rescued = old["result"]["slot"]["complete"] * (1 - results["original"]["complete"])
    return {
        "novel": 1,
        "miss": old["miss"],
        "rescued": rescued,
        "panels": len(gp),
        "seams": old["seams"],
        "pairs": costs,
        "scores": results,
    }


def tables(rows):
    outputs = []
    for group, n in (("novel", 42), ("miss", 14), ("rescued", 28)):
        seq = [r for r in rows if r.get(group)]
        if len(rows) != 500 or len(seq) != n:
            raise ValueError("Cohort drift")
        panels = sum(r["panels"] for r in seq)
        for mode in MODES:
            scores = [r["scores"][mode] for r in seq]
            effects = [
                s["complete"] - r["scores"]["original"]["complete"]
                for r, s in zip(seq, scores, strict=True)
            ]
            outputs.append(
                {
                    "group": group,
                    "mode": mode,
                    "n": n,
                    "panels": panels,
                    "seams": sum(r["seams"] for r in seq),
                    **{
                        k: sum(z[k] for z in scores)
                        for k in ("hits", "complete", "shifted")
                    },
                    "mean_um": round(sum(z["intended_um"] for z in scores) / panels),
                    "gains": effects.count(1),
                    "losses": effects.count(-1),
                }
            )
    return {"outline_factors.csv": outputs}


def run(root, paired, refs, full, published):
    from predict_stitch_program import digest, read

    from experiments.structure import novel_realization as source

    cfg = read(root / source.STUDY / "protocol.json")
    if (
        cfg["code"] != digest(Path(source.__file__))
        or cfg["paired"] != digest(paired / "paired.json")
        or cfg["refs"] != digest(refs)
    ):
        raise ValueError("Source drift")
    tag = {
        "archives": ARCHIVES,
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "metrics": digest(Path(metrics.__file__)),
    }
    if full:
        source.store.old.base.check(root / STUDY, "first")
    pop = source.store.old.cohort(paired, refs)
    source.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: evaluate(items, sig, pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)

    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
