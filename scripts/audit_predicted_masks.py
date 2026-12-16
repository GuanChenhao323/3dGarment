"""Freeze generated masks, then change only which incident choices are selected."""

import argparse
import json
from pathlib import Path

import torch
from audit_boundary_bundles import decision, restore
from audit_stitch_novelty import records
from boundary_bundles import encode, load
from certify_mask_freedom import certify
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from grade_conditional_links import STRATA
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from propose_bundle_graphs import FIT
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_prefix_beam import compare
from seam_fragments import signature
from stitch_topology import structure
from train_pair_readout import backbone

from sewable.gen.train import target_of

ARMS = ("joint", "conditional")
STAGES = ("wrong_counts", "wrong_degrees", "forced_wrong", "unresolved", "incidence")


def degrees(graph):
    counts = dict.fromkeys(graph[0], 0)
    for a, b, _ in graph[1]:
        counts[a[0]] += 1
        counts[b[0]] += 1
    return sorted(counts.values())


def check_plan(plan, base, fit, keys, vocab, logits, masks_cache, target, labels):
    slots, links = restore(fit, plan, False)
    key = tuple(sorted(slots.items()))
    if key not in masks_cache:
        masks_cache[key] = certify(slots, keys, vocab, logits)
    z = masks_cache[key]
    if z["status"] != "ok":
        raise ValueError("Missing known feasible solution")
    generated = shape(plan["actions"])
    checked_scores = compare(generated, target)
    if checked_scores != {k: base[k] for k in checked_scores}:
        raise ValueError("Old score changed")
    image = z["plans"]["image"]
    if image.get("actions") != plan["actions"]:
        raise ValueError("Verify fixed-mask optimum or tie")
    shift = z["plans"]["shift"].get("actions")
    control = compare(shape(shift) if shift else None, target)
    unique = z["unique"]
    info = decision(slots, links, labels)
    stage = next(
        k
        for k, ok in zip(
            STAGES,
            (
                not base["both"],
                degrees(generated) != degrees(target),
                unique["counts"] and not base["incidence"],
                not base["incidence"],
                True,
            ),
            strict=True,
        )
        if ok
    )
    if (stage == "incidence") != bool(base["incidence"]):
        raise ValueError("Inconsistent degrees")
    stats = dict(
        **{k: int(k == stage) for k in STAGES},
        roster=info["roster"],
        lengths=info["lengths"],
        occupancy=info["occupancy"],
        named_graph=info["named_graph"],
        forced=int(unique["counts"]),
        locked_miss=int(unique["counts"] and not base["incidence"]),
        fixed_pair=int(unique["partners"]),
        fixed_flip=int(unique["signed"]),
        shift_valid=control["valid"],
    )
    for k in ("incidence", "oriented", "exact"):
        stats.update(
            {
                k: base[k],
                "shift_" + k: control[k],
                "gain_" + k: int(base[k] > control[k]),
                "lost_" + k: int(base[k] < control[k]),
            }
        )
    return {"stats": stats, "proof": z}


def tables(rows):
    summary = []
    for tag in STRATA:
        g = [r for r in rows if tag in r["tags"]]
        if not g:
            continue
        for k in ARMS:
            cells = [r["results"][k]["stats"] for r in g]
            summary.append(
                dict(
                    support=tag,
                    method=k,
                    n=len(g),
                    **{f: sum(c[f] for c in cells) for f in cells[0]},
                )
            )
    return {"scores.csv": summary}


@torch.no_grad()
def run(features, data, serial, plain, archive, paired, refs, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "val")
    fit = archive / "fit"
    m, pf = inputs(root / "plans", "all", "plan_conditional_links")
    b, bf = inputs(root / "topology", "all", "grade_conditional_links")
    if not (
        m["fit"] == FIT == digest(fit / "all/done.json")
        and cfg["paired"] == m["paired"] == digest(paired / "paired.json")
        and b["refs"] == digest(refs)
    ):
        raise ValueError("Mixed sources")
    params = read(fit / "all/done.json")
    net, keys, vocab = load(fit, data, plain, cfg, x)
    logits = torch.cat([net.net(x[:112]), net.net(x[112:])]).numpy().astype(float)
    items = list(records(paired / "geometry.val.jsonl"))
    truth = cohort(paired, refs)
    out = root / "predicted_masks"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **m["helpers"],
                **b["helpers"],
                **signature(
                    (
                        "audit_boundary_bundles",
                        "certify_mask_freedom",
                        "audit_conditional_masks",
                        "audit_stitch_novelty",
                        "grade_conditional_links",
                    )
                ),
            },
            "archives": [
                digest(root / k / "all/done.json") for k in ("plans", "topology")
            ],
            "fit": FIT,
        },
    )
    h = digest(out / "protocol.json")
    rows = []
    saved = {}
    pilot = None if first else inputs(out, "first", "audit_predicted_masks")[1]
    for i in PILOT if first else range(1, 501):
        name = f"case_{i:03d}.json"
        p = checked(root / "plans", pf, i)
        t = checked(root / "topology", bf, i)
        if (
            items[i - 1]["garment_id"] != truth[i - 1]["garment_id"]
            or t["input"][0] != pf[name]
        ):
            raise ValueError("Different input")
        labels = encode(json.loads(target_of(items[i - 1])))
        target = structure(json.loads(truth[i - 1]["geometry_text"]))
        cache = {}
        results = {
            k: check_plan(
                p["plans"][k],
                t["results"][k],
                params,
                keys,
                vocab,
                logits[[i - 1, (i - 1 + 250) % 500]],
                cache,
                target,
                labels,
            )
            for k in ARMS
        }
        row = json.loads(
            json.dumps(
                {
                    "rank": i,
                    "source": h,
                    "input": [pf[name], bf[name]],
                    "tags": t["tags"],
                    "results": results,
                },
                allow_nan=False,
            )
        )
        if pilot and i in PILOT and checked(out, pilot, i) != row:
            raise ValueError("Pilot changed")
        record_json(out / name, row)
        saved[name] = digest(out / name)
        rows.append(row)
        if i % 50 == 0:
            print("mask replay", i, flush=True)
    finish(out, "first" if first else "all", saved, tables(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "archive",
        "paired",
        "refs",
        "root",
    ):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
