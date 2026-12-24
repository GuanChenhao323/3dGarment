"""Same-correspondence contrasts for paired seam requests under supplied profiles."""

import argparse
import json
from pathlib import Path

import torch
from draw_panel_vectors import proposals
from guard_cut_geometry import failures
from minimum_seam_radius import individual
from ordered_maps import alternatives
from score_rule_recovery import expected
from score_stitch_program import parse_output, reference
from witness_closure import counts, generate
from witness_obstructions import minimum_counts

from experiments.structure import audit_novel_counts as old
from experiments.structure import draw_novel_counts as src
from sewable.gen.stitch_program import compact

SPEC = Path("docs/novel-closure.md")
STUDY = "novel_closure"
DRAW = "85729e5fc6ca5880e357e44f3609df18859010d90f9e7d306095ad5bc8beec6e"
ARMS = ("predicted", "free", "equal", "shift")
METRICS = ("excluded", "over")


def contrast(blocks, n, local):
    def costs(mapping):
        z = local(mapping)
        if len(mapping) % 2:
            raise ValueError("Broken stitch")
        offset = len(mapping) // 2
        if len(z) != len(ARMS) or any(not 0 <= a <= b <= offset for a, b in z):
            raise ValueError("Wrong local counts")
        vec = [v for pair in z for v in pair]
        for pair in z[1:]:
            for a, b in zip(z[0], pair, strict=True):
                vec.extend([offset + b - a, offset + a - b])
        return vec

    if sum(len(row[0][0]) for block in blocks for row in block) != 2 * n:
        raise ValueError("Wrong total")
    data = iter(minimum_counts(blocks, costs))
    best = {arm: {k: next(data) for k in METRICS} for arm in ARMS}
    pairs = {}
    for arm in ARMS[1:]:
        pairs[arm] = {}
        for k in METRICS:
            lo, hi = next(data) - n, n - next(data)
            if not lo <= best[arm][k] - best["predicted"][k] <= hi:
                raise ValueError("Broken interval")
            pairs[arm][k] = {"low": lo, "high": hi}
    return best, pairs


def intervention(ctx, i, t, item):
    net, x, cls, _, vec, _ = ctx
    image = x[i - 1 : i]
    codes = item["rules"]
    policies = {
        "predicted": codes,
        "equal": [0] * len(codes),
        "shift": codes[1:] + codes[:1],
    }
    drawings = generate(net, image, t, vec, cls, item, policies)
    drawings["free"] = proposals(net, image, t, vec, cls, item["drawing"], codes)[
        "free"
    ]["drawing"]
    return drawings


def assess(drawings, target, truth):
    source = old.structure(drawings["predicted"]["geometry"])
    blocks = alternatives(source, target)
    addr = {u for a, b, _ in source[1] for u in (a, b)}
    cache = {}
    extra = {}
    for arm in ARMS:
        d = drawings[arm]
        if d["status"] != "ok":
            extra[arm] = {"rejected": 1, "cut": 0}
            continue
        if old.structure(d["geometry"]) != source:
            raise ValueError("Changed sewing map")
        p = parse_output(compact(d["geometry"]), "geometry")[0]
        extra[arm] = {"rejected": 0, "cut": int(bool(failures(p)))}
        cache[arm] = (
            {a: individual(p.edge(a), 10.0)[0] for a in addr},
            {a: p.edge(a).length() for a in addr},
        )

    def local(mapping):
        return [
            counts(mapping, source, truth, *cache[k])
            if k in cache
            else [len(mapping) // 2] * 2
            for k in ARMS
        ]

    best, pairs = contrast(blocks, len(truth), local)
    return {
        "n": len(truth),
        "scores": {k: {**best[k], **extra[k]} for k in ARMS},
        "pairs": pairs,
    }


def tables(rows):
    if len(rows) != 42 or len({r["rank"] for r in rows}) != 42:
        raise ValueError("Wrong denominator")
    scores = []
    pairs = []
    for group in ("all", "exact", "other"):
        sub = [
            r for r in rows if r["eligible"] and (group == "all" or r["group"] == group)
        ]
        for arm in ARMS:
            xs = [x["scores"][arm] for x in sub]
            scores.append(
                {
                    "group": group,
                    "arm": arm,
                    "eligible": len(xs),
                    "seams": sum(x["n"] for x in sub),
                    **{f: sum(z[f] for z in xs) for f in xs[0]},
                    "no_exclusions": sum(z["excluded"] == 0 for z in xs),
                }
            )
        for arm in ARMS[1:]:
            for metric in METRICS:
                xs = [x["pairs"][arm][metric] for x in sub]
                w = sum(z["low"] > 0 for z in xs)
                l = sum(z["high"] < 0 for z in xs)
                tie = sum(z["low"] == z["high"] == 0 for z in xs)
                pairs.append(
                    {
                        "group": group,
                        "control": arm,
                        "metric": metric,
                        "low": sum(z["low"] for z in xs),
                        "high": sum(z["high"] for z in xs),
                        "win": w,
                        "loss": l,
                        "tie": tie,
                        "sensitive": len(xs) - w - l - tie,
                    }
                )
    return {"novel_closure.csv": scores, "novel_closure_pairs.csv": pairs}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    prior,
    trained,
    root,
    paired,
    refs,
    published,
):
    old.private(root)
    path = root / src.STUDY / "drawings"
    files = old.bind(path, DRAW)
    weights = [
        old.digest(p / "done.json") for p in (plain, relations, fit, prior, trained)
    ]
    if weights != old.read(path / "protocol.json")["weights"]:
        raise ValueError("Changed weights")
    parent = root / old.STUDY
    ix = old.bind(parent, src.ARCHIVES[old.STUDY])
    ids = [i for i in range(1, 501) if old.checked(parent, ix, i)["novel"]]
    out = root / STUDY
    stamp = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "draw": DRAW,
        "prior": src.ARCHIVES[old.STUDY],
        "weights": weights,
        "paired": old.digest(paired / "paired.json"),
        "refs": old.digest(refs),
        "helpers": src.signature(
            (
                "witness_closure",
                "witness_obstructions",
                "ordered_maps",
                "draw_panel_vectors",
                "minimum_seam_radius",
                "seam_reach",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", stamp)
    if old.read(out / "protocol.json") != stamp:
        raise ValueError("Changed sources")
    ctx = src.context(
        features, data, serial, plain, relations, fit, prior, trained, paired
    )
    truth = old.cohort(paired, refs)
    for part, ranks in (("first", ids[:8]), ("all", ids)):
        rows = []
        for i in ranks:
            data = old.checked(path, files, i)
            stats = old.checked(parent, ix, i)["stats"]
            row = {
                "rank": i,
                "eligible": stats["profile_oriented"],
                "input": files[f"case_{i:03d}.json"],
            }
            if row["eligible"]:
                item = data["entries"][data["owners"]["profile"]]
                drawings = intervention(ctx, i, data["actions"]["profile"], item)
                ref = truth[i - 1]
                target = old.structure(json.loads(ref["geometry_text"]))
                grades = assess(drawings, target, expected(*reference(ref)))
                row.update(
                    drawings=drawings,
                    group="exact" if stats["profile_exact"] else "other",
                    **grades,
                )
            rows.append(row)
        src.save(out, part, rows, published, tables(rows) if part == "all" else None)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "trained",
        "root",
        "paired",
        "refs",
    ):
        p.add_argument(name, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
