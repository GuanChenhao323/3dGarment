"""Resolve predicted disagreement on mirrored pairs without reference programs."""

import argparse
from pathlib import Path

from predict_stitch_program import digest

from experiments.structure import reflected_stitches as src

STUDY = "reflected_consensus"
SPEC = Path("docs/reflected-consensus.md")
PARENT = "dcc9c0f5eff53af575b7a1fa0e774d59d6fc451d334c1e0db10d121ff88b372e"
BUNDLE = "aeb8923e5aaaaf283f2d45e2efe40a960d70d60d2058998378a6c3ffe2e909d9"
MODES = ("original", "first", "second", "midpoint", "confidence")


def transport(op, swap):
    return [op[0], 1 - op[1], op[2]] if op and swap else op


def choices(sizes, links, rows, confidence):
    rows = src.normalize(sizes, rows)
    r = src.reflection(sizes, links)
    idx = {x[:3]: i for i, x in enumerate(rows)}
    options = []
    eligible = 0
    for i, (a, b, f, x) in enumerate(rows):
        if a not in r or b not in r:
            continue
        u, v = r[a], r[b]
        j = idx.get((min(u, v), max(u, v), f), -1)
        if j <= i:
            continue
        eligible += 1
        y = transport(rows[j][3], u > v)
        same = x and y and x[:2] == y[:2]
        if x == y or (same and abs(x[2] - y[2]) < 1e-6):
            continue

        def share(z, swap=u > v):
            return [z, transport(z, swap)]

        pair = [x, rows[j][3]]
        mid = share([*x[:2], (x[2] + y[2]) / 2]) if same else pair
        p, q = confidence[rows[i][:3]], confidence[rows[j][:3]]
        best = mid if p == q else share(x if p > q else y)
        options.append(
            {
                "indices": [i, j],
                "original": pair,
                "first": share(x),
                "second": share(y),
                "midpoint": mid,
                "confidence": best,
                "tied": int(p == q),
                "numeric": int(bool(same)),
            }
        )
    return {"eligible": eligible, "options": options}


def freeze(items, sig):
    pred, q, h = items
    if not (
        pred["input"][src.HEIGHT] == q["input"][src.HEIGHT] == sig[src.HEIGHT]
        and pred["rank"] == q["rank"] == h["rank"]
    ):
        raise ValueError("Different inputs")
    plan = h["plans"]["height"]
    sizes, pairs = src.named(plan)
    rows = [
        src.canonical(*s, op) for s, op in zip(pairs, plan["operations"], strict=True)
    ]
    if sizes != pred["sizes"] or sorted(rows) != src.normalize(
        sizes, pred["arms"]["original"]
    ):
        raise ValueError("Different stitching")
    confidence = {}
    for z in q["rows"]:
        p = z["probs"][z["orig"]]
        if not 0 <= p <= 1 or p != max(z["probs"]):
            raise ValueError("Invalid confidence")
        for i in z["slots"]:
            key = rows[i][:3]
            if key in confidence:
                raise ValueError("Repeated slot")
            confidence[key] = p
    if len(confidence) != len(rows):
        raise ValueError("Missing probability")
    return choices(sizes, pred["links"], rows, confidence)


def run(root, full, published):
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "helper": digest(Path(src.__file__)),
        "archives": {
            src.STUDY: PARENT,
            "bundle_success": BUNDLE,
            src.HEIGHT: src.prior.source.ARCHIVES[src.HEIGHT],
        },
    }
    if full:
        src.store.old.base.check(root / STUDY, "first")
    src.store.stage(
        root, STUDY, tag, full, published, lambda i, items, sig: freeze(items, sig)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
