"""Audit amount evidence on the same positive training records and queries."""

import argparse
from pathlib import Path

import numpy as np
import torch
from exchange_program_boxes import (
    FILES,
    GRADE,
    LIMITS,
    PILOT,
    PRED,
    area,
    backbone,
    boxes,
    checked,
    cohort,
    collect,
    digest,
    expected,
    inputs,
    labels,
    named_keys,
    normalized,
    private,
    read,
    reference,
    reference_box,
    save,
    seal,
    signature,
)

EXCHANGE = "cf4f332305b09633aa6bac3d7c7dd314c400b1678098cd892f1a4b98fb081f1d"
PLAN = Path("docs/program-box-amount.md")


def contrast(values, a, b, c):
    ab = a | b
    ac = a | c
    x = area(values[ab], a[ab])
    result = {"amount": x}
    if c.any():
        y = area(values[ac], a[ac])
        z = area(values, a)
        if abs(z - (x * b.sum() + y * c.sum()) / (b.sum() + c.sum())) > 1e-12:
            raise ValueError("AUC decomposition")
        result.update(other=y, full=z, roles=area(values, ab), difference=y - x)
    return result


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

    positive = compatible.all(1)
    negative = ~same.all(1)
    wrong = ~positive & ~negative
    if limits["all_records"] != int(positive.sum()):
        raise ValueError("Positive drift")
    if not positive.any() or not wrong.any():
        return {}
    return {
        "rows": [contrast(sim[j - 1, ids], positive, wrong, negative) for j in donors]
    }


def totals(rows):
    out = []
    for subset in ("amount", "common"):
        g = [
            r
            for r in rows
            if r.get("rows") and (subset == "amount" or "other" in r["rows"][0])
        ]
        if not g:
            raise ValueError("No observations")
        _, ix = np.unique([r["key"] for r in g], return_inverse=True)
        size = np.bincount(ix)
        boot = np.random.default_rng(1212).integers(len(size), size=(10000, len(size)))
        for k in (
            ("amount",)
            if subset == "amount"
            else ("amount", "other", "full", "roles", "difference")
        ):
            v = np.array(
                [[r["rows"][0][k], np.mean([z[k] for z in r["rows"][2:]])] for r in g]
            )
            delta = v[:, 0] - v[:, 1]
            total = np.bincount(ix, weights=delta)
            lo, hi = np.percentile(total[boot].sum(1) / size[boot].sum(1), [2.5, 97.5])
            out.append(
                {
                    "subset": subset,
                    "measure": k,
                    "n": len(g),
                    "plans": len(size),
                    "donors": sum(len(r["rows"]) - 2 for r in g),
                    "own_ppm": round(v[:, 0].mean() * 1e6),
                    "peer_ppm": round(v[:, 1].mean() * 1e6),
                    "delta_ppm": round(delta.mean() * 1e6),
                    "low_ppm": round(lo * 1e6),
                    "high_ppm": round(hi * 1e6),
                }
            )
    return {"boxprog_amount.csv": out}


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
    prior = root / "program_box_exchange"
    _, past = inputs(prior, "all", "exchange_program_boxes")
    if digest(prior / "all/done.json") != EXCHANGE:
        raise ValueError("Exchange")
    stamp = {
        "exchange": EXCHANGE,
        "plan": digest(PLAN),
        "limits": LIMITS,
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "helpers": signature(
            (
                *FILES.values(),
                "audit_program_boxes",
                "exchange_program_boxes",
                "score_rule_recovery",
                "bundle_neighbors",
                "program_capacity",
            )
        ),
    }
    out = root / "program_box_amount"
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
            prev = checked(prior, past, i)
            donors = prev["donors"]
            if prev["input"] != sig or donors[0] != i:
                raise ValueError("Peer sets")
            extra = {}
            if z["complete"] and len(donors) > 2 and b["support"]:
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
                for j, r in enumerate(extra.get("rows", [])):
                    if "full" in r and any(
                        r[k] != prev[k][j][0] for k in ("full", "roles")
                    ):
                        raise ValueError("Ranking changed")
            rows.append(
                {
                    "rank": i,
                    "key": prev["key"],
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
