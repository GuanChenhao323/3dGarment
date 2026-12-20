"""Evaluate ranking of compatible training records at fixed generated structure."""

import argparse
from pathlib import Path

import numpy as np
import torch
from grade_program_boxes import PRED, cohort, expected, reference, save
from predict_program_boxes import (
    PILOT,
    backbone,
    boxes,
    checked,
    collect,
    digest,
    inputs,
    labels,
    named_keys,
    private,
    read,
    seal,
    signature,
)

GRADE = "e8c8a43e2b757c0c78dc72d40ad4563fbc912e137ba46a46e7e5f5d89b257130"
FILES = {
    "typed_draw": "plan_typed_links",
    "draw": "draw_conditional_links",
    "program_boxes": "predict_program_boxes",
    "program_boxes_grade": "grade_program_boxes",
    "neutral_grade": "grade_neutral_joint",
}


from collections import defaultdict
from hashlib import sha256

from audit_program_boxes import reference_box
from predict_program_boxes import normalized

LIMITS = "a26b5dfec3caf4dad436e453928323fcfae85f1fe7fdc4da3fb9683637ed2695"
PLAN = Path("docs/program-box-exchange.md")


def area(sim, pos):
    if not pos.any() or pos.all():
        raise ValueError("Ranking requires two classes")
    neg = np.sort(sim[~pos])
    p = sim[pos]
    return float(
        (
            np.searchsorted(neg, p, side="left") + np.searchsorted(neg, p, side="right")
        ).mean()
        / (2 * len(neg))
    )


def support(plan, obj, b, decoder, bank, index, truth, trace, sim, donors, limits):
    stitches = obj["stitches"]
    groups = labels(decoder, plan, bank, stitches)
    selected = {
        k: v[i]
        for k, v, i in zip(decoder.keys, decoder.vocab, plan["picks"], strict=True)
        if i
    }
    tags = named_keys(
        {k: v for k, v in selected.items() if len(k) == 1},
        {k: v for k, v in selected.items() if len(k) == 2},
        stitches,
    )
    ranks = [
        next(i for i, (x, y, _) in enumerate(group) if (a, b) == (x, y))
        for _, _, group, a, b in tags
    ]
    ids = sorted(set.intersection(*(set(index[h]) for h, _, _ in groups)))
    if len(ids) != b["support"] or not set(b["pool"]) <= set(ids):
        raise ValueError("Different coverage")
    if not ids:
        return {"fallback": 1}
    old = b["rules"]["typed"]
    addresses = [None] * len(stitches)
    for h, ix, options in groups:
        if [old[i] for i in ix] not in options:
            raise ValueError("Lost typed command")
        for i in ix:
            addresses[i] = h, ranks[i]

    def row(i):
        return [tuple(column[j] for column in index[h][i]) for h, j in addresses]

    tt, low, high = reference_box(truth, trace)
    tags, _, a, z = boxes([row(i) for i in ids])
    same = tags == tt
    compatible = same & (a <= high) & (z >= low)

    out = {}
    for key, mask in (("roles", same), ("full", compatible)):
        pos = mask.all(1)
        if key == "full" and int(pos.sum()) != limits["all_records"]:
            raise ValueError("Lost records")
        if int(pos.any()) != limits["all_union" if key == "full" else "all_side"]:
            raise ValueError("Inconsistent support")
        if not pos.any() or pos.all():
            continue
        rec = []
        for j in donors:
            query = sim[j - 1, ids]
            pick = np.argsort(-query, kind="stable")[:64]
            if not rec and [ids[t] for t in pick] != b["pool"]:
                raise ValueError("Changed query")
            rec.append([area(query, pos), int(pos[pick].any())])
        out[key] = rec
    return out


def totals(rows):
    result = []
    for k in ("full", "roles"):
        for peers in (False, True):
            g = [r for r in rows if k in r and (len(r[k]) > 2 or not peers)]
            if not g:
                raise ValueError("Empty subset")
            _, ix = np.unique([r["key"] for r in g], return_inverse=True)
            size = np.bincount(ix)
            boot = np.random.default_rng(1212).integers(
                len(size), size=(10000, len(size))
            )
            for col, metric in enumerate(("auc", "top64")):
                actual = np.array([r[k][0][col] for r in g])
                for arm in ("shift", "peer") if peers else ("shift",):
                    alt = np.array(
                        [
                            r[k][1][col]
                            if arm == "shift"
                            else np.mean([z[col] for z in r[k][2:]])
                            for r in g
                        ]
                    )
                    diff = actual - alt
                    total = np.bincount(ix, weights=diff)
                    low, high = np.percentile(
                        total[boot].sum(1) / size[boot].sum(1), [2.5, 97.5]
                    )
                    result.append(
                        {
                            "task": k,
                            "subset": "repeated" if peers else "all",
                            "metric": metric,
                            "control": arm,
                            "n": len(g),
                            "plans": len(size),
                            "other_images": sum(len(r[k]) - 2 for r in g)
                            if arm == "peer"
                            else len(g),
                            "own_ppm": round(actual.mean() * 1e6),
                            "other_ppm": round(alt.mean() * 1e6),
                            "delta_ppm": round(diff.mean() * 1e6),
                            "low_ppm": round(low * 1e6),
                            "high_ppm": round(high * 1e6),
                        }
                    )
    return {"boxprog_exchange.csv": result}


@torch.no_grad()
def run(features, data, serial, plain, paired, root, refs, first, published):
    private(root)
    torch.set_num_threads(1)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in src}
    m = src["program_boxes"][0]
    if not (
        h["program_boxes"] == PRED
        and h["program_boxes_grade"] == GRADE
        and m["sources"]["typed_draw"] == h["typed_draw"]
        and src["neutral_grade"][0]["refs"] == digest(refs)
        and src["neutral_grade"][0]["paired"] == digest(paired / "paired.json")
        and m["data"] == digest(data / "protocol.json")
        and m["plain"] == digest(plain / "done.json")
    ):
        raise ValueError("Source")
    path = root / "program_box_limits"
    _, rowfiles = inputs(path, "all", "audit_program_boxes")
    if digest(path / "all/done.json") != LIMITS:
        raise ValueError("Limits")
    stamp = {
        "plan": digest(PLAN),
        "limits": LIMITS,
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "helpers": signature(
            (
                *FILES.values(),
                "audit_program_boxes",
                "score_rule_recovery",
                "bundle_neighbors",
                "program_capacity",
            )
        ),
    }
    out = root / "program_box_exchange"
    if not published:
        fit = root / "typed_fit/all/done.json"
        _, x, cfg = backbone(features, data, serial, plain, "train")
        if len(x) != 10000 or digest(fit) != src["typed_draw"][0]["fit"]:
            raise ValueError("Fit")
        model = read(fit)
        decoder, lookup = collect(data, paired, cfg, model)
        index = {
            h: dict(zip(ids.tolist(), records, strict=True))
            for h, (ids, records) in lookup.items()
        }
        _, q, cfg2 = backbone(features, data, serial, plain, "val")
        if cfg != cfg2 or len(q) != 500:
            raise ValueError("Features")
        sim = (normalized(q) @ normalized(x).T).numpy()
        peers = defaultdict(list)
        for j in range(1, 501):
            p = checked(root / "typed_draw", src["typed_draw"][1], j)["plans"]["joint"]
            peers[tuple(p["picks"])].append(j)
        truth = cohort(paired, refs)
        rows = []
        for i in PILOT if first else range(1, 501):
            sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
            t, d, b, g, n = [checked(root / k, f, i) for k, (_, f) in src.items()]
            if (
                b["input"]["typed_draw"] != sig["typed_draw"]
                or g["input"]["program_boxes"] != sig["program_boxes"]
            ):
                raise ValueError("Generation")
            z = g["scores"]["whole"]
            limits = checked(path, rowfiles, i)
            key = tuple(t["plans"]["joint"]["picks"])
            donors = [i, 1 + (i + 249) % 500, *[j for j in peers[key] if j != i]]
            extra = {}
            if z["complete"]:
                obj = d["drawings"][d["owners"]["joint"]]["free"]["drawing"]["geometry"]
                extra = support(
                    t["plans"]["joint"],
                    obj,
                    b,
                    decoder,
                    model["bank"],
                    index,
                    expected(*reference(truth[i - 1])),
                    n["proof"]["initial"]["correspondence"],
                    sim,
                    donors,
                    limits,
                )
            rows.append(
                {
                    "rank": i,
                    "key": sha256(repr(key).encode()).hexdigest(),
                    "donors": donors,
                    "input": sig,
                    "unseen": g["unseen"],
                    "novel": g["novel"],
                    "complete": z["complete"],
                    "hit": z["program"],
                    **extra,
                }
            )
        seal(out, stamp, rows, first)
    part = "first" if first else "all"
    print(digest(out / part / "done.json"))
    if first:
        return
    old, idx = inputs(out, part, Path(__file__).stem)
    if old != stamp:
        raise ValueError("Protocol")
    save(out / "all", totals([checked(out, idx, i) for i in range(1, 501)]), published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root", "refs"):
        p.add_argument(k, type=Path)
    for k in ("first", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
