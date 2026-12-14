"""Diagnose panel-count errors by revealing reference quotas with right or shifted images."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import supervision
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from decode_planned_stitches import predict
from direct_gather_mode import finish
from draw_port_stream import checked
from partition_planned_support import GROUPS
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_joint_runs import effect
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import contour_key, structure
from summarize_visual_mates import interval
from train_pair_readout import backbone
from train_panel_counts import extract
from train_planned_stitches import ARMS, load

from sewable.gen.train import target_of

STAGES = ("blind", "quota", "shift")
FIELDS = ("valid", "both", "incidence", "sewn_order", "oriented", "collapsed", "exact")


def tables(rows):
    scores = []
    pairs = []
    for tag in ("all", "unseen", *GROUPS):
        g = [r["results"] for r in rows if tag in r["tags"]]
        if not g:
            continue
        for arm in ARMS:
            for stage in STAGES:
                data = {k: sum(r[arm][stage][k] for r in g) for k in FIELDS}
                scores.append(
                    dict(support=tag, stage=stage, method=arm, n=len(g), **data)
                )
            for b in ("blind", "shift"):
                keys = FIELDS[2:]
                dif = np.array(
                    [[r[arm]["quota"][k] - r[arm][b][k] for k in keys] for r in g]
                )
                for k, x, ci in zip(keys, dif.T, interval(dif), strict=True):
                    pairs.append(dict(arm=arm, **effect(tag, "quota", b, k, x, ci)))
    return {"scores.csv": scores, "pairs.csv": pairs}


def get_budget(ref, case):
    obj = json.loads(target_of(case))
    target = structure(obj)
    if any(
        ref[k] != case[k] for k in ("images", "garment_id", "design_id", "split")
    ) or target != structure(json.loads(ref["geometry_text"])):
        raise ValueError("Paired reference changed")
    t = supervision({**obj, "relations": [0] * len(obj["stitches"])})[1]
    if contour_key(*target) != contour_key(*shape(t)):
        raise ValueError("Reference serialization changed structure")
    return target, extract(t)


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    fit,
    paired,
    refs,
    decoded,
    struct,
    support,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    nets = load(fit, plain, data, cfg, x)
    dm, df = inputs(decoded, "all", "decode_planned_stitches")
    sm, sf = inputs(struct, "all", "grade_planned_stitches")
    pm, pf = inputs(support, "all", "partition_planned_support")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and not dm["small"]
        and digest(paired / "paired.json")
        == dm["paired"]
        == pm["paired"]
        == cfg["paired"]
        and sm["refs"] == digest(refs) == pm["refs"]
        and sm["draw"] == digest(decoded / "protocol.json")
        and pm["source"] == digest(struct / "all/done.json")
        and dm["fit"] == digest(fit / "all/done.json")
        and len(x) == 500
    ):
        raise ValueError("Changed study")
    cases = cohort(paired, refs)
    geom = list(records(paired / "geometry.val.jsonl"))
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "train_planned_stitches",
                    "train_panel_counts",
                    "anonymous_pattern",
                    "audit_stitch_novelty",
                    "train_pair_readout",
                    "decode_planned_stitches",
                    "score_prefix_beam",
                    "audit_sewn_order",
                    "stitch_topology",
                    "score_anonymous_beam",
                    "score_coupled_images",
                    "partition_planned_support",
                    "draw_port_stream",
                    "summarize_visual_mates",
                    "score_joint_runs",
                )
            ),
            "sources": [
                digest(p / "all/done.json") for p in (decoded, struct, support)
            ],
            "shift": "preceding 113 to 500 cyclic",
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "reveal_panel_budgets")[1]
    files = {}
    rows = []
    for start in range(113, 121 if first else 501, 8):
        ids = list(range(start, min(start + 8, 501)))
        if pilot and start == 113:
            for i in ids:
                name = f"case_{i:03d}.json"
                rows.append(checked(out, pilot, i))
                files[name] = digest(out / name)
            continue
        shift = [500 if i == 113 else i - 1 for i in ids]
        targets, plans = zip(
            *(get_budget(cases[i - 1], geom[i - 1]) for i in ids), strict=True
        )
        image = x[[i - 1 for i in ids + shift]]
        draws = {a: predict(nets[a], image, plans + plans, False) for a in ARMS}
        for j, i in enumerate(ids):
            name = f"case_{i:03d}.json"
            d, s, p = (
                checked(root, f, i)
                for root, f in ((decoded, df), (struct, sf), (support, pf))
            )
            if p["input"] != sf[name] or d["input"] != s["input"]:
                raise ValueError("Different plans")
            results = {}
            seq = {}
            for a in ARMS:
                blind = d["greedy"][a]["actions"]
                seq[a] = {
                    k: draws[a][j + off]["actions"]
                    for k, off in (("quota", 0), ("shift", len(ids)))
                }
                if extract(blind) == plans[j] and seq[a]["quota"] != blind:
                    raise ValueError("Equal quota drift")
                stats = {k: compare(shape(t), targets[j]) for k, t in seq[a].items()}
                if not all(v["both"] for v in stats.values()):
                    raise ValueError("Quota failure")
                stats["blind"] = s["results"]["greedy"][a]
                results[a] = stats
            r = {
                "rank": i,
                "source": stamp,
                "tags": p["tags"],
                "results": results,
                "quota": plans[j],
                "actions": seq,
                "shift": shift[j],
            }
            record_json(out / name, r)
            files[name] = digest(out / name)
            rows.append(r)
        if start % 64 == 49:
            print(start, flush=True)
    if len(rows) != (8 if first else 388):
        raise ValueError("Incomplete experiment")
    finish(out, "first" if first else "all", files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "fit",
        "paired",
        "refs",
        "decoded",
        "struct",
        "support",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
