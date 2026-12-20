"""Privileged support of retained and discarded training boxes on complete drawings."""

import argparse
from pathlib import Path

import numpy as np
import torch
from grade_program_boxes import PRED, cohort, expected, reference, save, score
from predict_program_boxes import (
    PILOT,
    backbone,
    boxes,
    checked,
    collect,
    digest,
    expand,
    inputs,
    labels,
    named_keys,
    private,
    read,
    seal,
    signature,
)
from score_rule_recovery import pair

GRADE = "e8c8a43e2b757c0c78dc72d40ad4563fbc912e137ba46a46e7e5f5d89b257130"
FILES = {
    "typed_draw": "plan_typed_links",
    "draw": "draw_conditional_links",
    "program_boxes": "predict_program_boxes",
    "program_boxes_grade": "grade_program_boxes",
    "neutral_grade": "grade_neutral_joint",
}


def reference_box(truth, trace):
    kinds = []
    lo = []
    hi = []
    for link in trace:
        a, b = link["gt"]
        k, donor, v, length = truth[pair(a, b)]
        if k == "seam_equal":
            kinds.append(0)
            lo.append(0.0)
            hi.append(0.0)
            continue
        kinds.append((1 if k == "ease" else 3) + int(tuple(a) != donor))
        width = 3 * (v + int(k == "ease")) / max(length, 1e-12)
        lo.append(v - width)
        hi.append(v + width)
    return np.array(kinds), np.array(lo), np.array(hi)


def support(plan, obj, b, decoder, bank, index, truth, trace):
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
    pos = {i: j for j, i in enumerate(ids)}
    results = {}
    for k, subset in (
        ("all", ids),
        ("retained", b["pool"]),
        ("selected", b["chosen"]["whole"]),
    ):
        ix = [pos[i] for i in subset]
        ok = compatible[ix].all(1)
        results[k + "_side"] = int(same[ix].all(1).any())
        results[k + "_records"] = int(ok.sum())
        results[k + "_union"] = int(ok.any())
        results[k + "_independent"] = int(compatible[ix].any(0).all())
        if ok.any():
            take = ix[np.flatnonzero(ok)[0]]
            left = np.maximum(low, a[take])
            right = np.minimum(high, z[take])
            values = (left + right) / 2
            codes = [
                0
                if not t
                else ["ease" if t < 3 else "gather", int((t - 1) % 2), float(v)]
                for t, v in zip(tt, values, strict=True)
            ]
            if not score(truth, stitches, expand(obj, codes), trace)["all"][
                "full_rule"
            ]:
                raise ValueError("Incompatible witness")
    ix = [pos[i] for i in b["chosen"]["whole"]]
    results["selected_common"] = int(
        same[ix].all() and np.all(a[ix].max(0) <= high) and np.all(z[ix].min(0) >= low)
    )
    return {"fallback": 0, **results}


STAGES = (
    "all_independent",
    "all_union",
    "retained_union",
    "selected_union",
    "selected_common",
)


def totals(rows):
    counts = []
    for group, n in (("all", 500), ("unseen", 111), ("novel", 42)):
        g = [r for r in rows if group == "all" or r[group]]
        if len(g) != n:
            raise ValueError("Missing drawing")
        d = [r for r in g if r["complete"]]
        active = [r for r in d if not r["fallback"]]
        for r in active:
            checks = [r[k] for k in (*STAGES, "hit")]
            if sorted(checks, reverse=True) != checks:
                raise ValueError("Support chain")
        counts.append(
            {
                "group": group,
                "n": n,
                "complete": len(d),
                "fallback": len(d) - len(active),
                "fallback_hit": sum(r["hit"] for r in d if r["fallback"]),
                **{
                    k: sum(r[k] for r in active)
                    for k in (
                        "all_side",
                        "retained_side",
                        "selected_side",
                        *STAGES,
                        "hit",
                    )
                },
                "sum_hit": sum(r["hit"] for r in d),
            }
        )
    if counts[0]["sum_hit"] != 98:
        raise ValueError("Different prediction")
    return {"boxprog_support.csv": counts}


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
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "helpers": signature(
            (
                *FILES.values(),
                "score_rule_recovery",
                "bundle_neighbors",
                "program_capacity",
            )
        ),
    }
    out = root / "program_box_limits"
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
                )
            rows.append(
                {
                    "rank": i,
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
