"""Separate assignment of panels from assignment within a panel, with unchanged scores."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from sewable.eval import metrics
from sewable.gen.stitch_program import compact

SPEC = Path("docs/novel-panel-slots.md")
STUDY = "novel_panel_slots"
ARM = "coupled_declared"
MODES = ("shape", "size", "degree", "slot")
EPS = 1e-6


def features(pattern):
    count = Counter(end[0] for s in pattern.stitches for end in (s.a, s.b))
    return {k: (p.n_edges(), count[k]) for k, p in pattern.panels.items()}


def restriction(cost, pred, gt, slots, mode):
    if (
        mode not in MODES
        or set(slots) != set(pred)
        or set(slots.values()) != set(gt)
        or len(pred) != len(gt)
    ):
        raise ValueError("Expected bijection")
    count = MODES.index(mode)
    allowed = np.array(
        [
            [
                slots[k] == v if mode == "slot" else pred[k][:count] == gt[v][:count]
                for v in gt
            ]
            for k in pred
        ]
    )
    r, c = linear_sum_assignment(np.where(allowed, cost, np.inf))
    return [
        (list(pred)[i], list(gt)[j], float(cost[i, j]))
        for i, j in zip(r, c, strict=True)
    ]


def score(p, gt, slots, raw):
    a, b = features(p), features(gt)
    if any(a[k] != b[v] for k, v in slots.items()):
        raise ValueError("Wrong slot signature")
    gp, gg = [metrics._geoms(obj, 2.0, "centroid") for obj in (p, gt)]
    cost = np.array(
        [[metrics.chamfer_2d(x.samples, y.samples) for y in gg] for x in gp]
    )
    if not np.isfinite(cost).all():
        raise ValueError("Invalid panel")
    n = len(gt.stitches)
    res = {}
    prior = 0
    for mode in MODES:
        pairs = restriction(cost, a, b, slots, mode)
        price = sum(z for _, _, z in pairs)
        if price < prior - EPS:
            raise ValueError("Decreasing cost")
        prior = price
        f = metrics.stitch_f1(p, gt, matching={"pairs": pairs})
        if mode == "shape":
            if (
                f["tp"] != raw["matched"]
                or round(f["f1"] * 1e6) != raw["f1_ppm"]
                or raw["complete"] != int(f["tp"] == n)
            ):
                raise ValueError("Changed assignment")
            base = price
        res[mode] = {
            "pairs": pairs,
            "extra_um": round((price - base) * 1000),
            "tie": int(abs(price - base) <= EPS),
            "hits": f["tp"],
            "complete": int(f["tp"] == n),
            "shifted": sum(slots[k] != v for k, v, _ in pairs),
        }
    return res


def evaluate(row, ref):
    from experiments.structure import novel_realization as source

    if not row["novel"]:
        return {"novel": 0}
    raw, final = (row["scores"][ARM][s] for s in ("raw", "final"))
    r = {
        "novel": 1,
        "valid": raw["valid"],
        "seams": row["seams"],
        "miss": final["address_miss"],
        "joint": final["joint"],
        "cut": final["t1_fail"],
    }
    if not raw["valid"]:
        return r
    batch = row["generated"]
    obj = batch["drawings"][batch["owners"][ARM]]["drawing"]["geometry"]
    g, t, declared = source.supplied(ref)
    if (
        obj["stitches"] != g["stitches"]
        or t != row["actions"]
        or batch["rules"]["declared"] != declared
    ):
        raise ValueError("Changed signed addresses")
    p = source.parse_output(compact(obj), "geometry")[0]
    gt = source.audit.reference(ref)[0]
    slots = {
        x["name"]: y["name"]
        for x, y in zip(
            g["panels"], json.loads(ref["geometry_text"])["panels"], strict=True
        )
    }
    return {**r, "result": score(p, gt, slots, raw)}


def tables(rows):
    seq = [r for r in rows if r["novel"]]
    if len(rows) != 500 or len(seq) != 42:
        raise ValueError("Wrong support")
    out = []
    for group in ("novel", "miss"):
        sub = [r for r in seq if r[group]]
        keep = [r["result"] for r in sub if r["valid"]]
        for mode in MODES:
            zs = [r[mode] for r in keep]
            gains = [
                z
                for r, z in zip(keep, zs, strict=True)
                if z["complete"] and not r["shape"]["complete"]
            ]
            out.append(
                {
                    "group": group,
                    "mode": mode,
                    "n": len(sub),
                    "valid": len(keep),
                    **{k: sum(r[k] for r in sub) for k in ("seams", "cut", "joint")},
                    **{
                        k: sum(z[k] for z in zs)
                        for k in ("hits", "complete", "extra_um", "shifted")
                    },
                    "gains": len(gains),
                    "tied_gains": sum(z["tie"] for z in gains),
                    "losses": sum(
                        r["shape"]["complete"] and not r[mode]["complete"] for r in keep
                    ),
                    "over_2mm": sum(z["extra_um"] > 2000 for z in gains),
                }
            )
    return {"novel_panel_slots.csv": out}


def run(root, paired, refs, receipt, full, published):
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
        "archives": {source.STUDY: receipt},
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
        lambda i, items, sig: evaluate(items[0], pop[i - 1]),
        tables,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs"):
        p.add_argument(k, type=Path)
    p.add_argument("receipt")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
