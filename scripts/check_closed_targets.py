"""Separate target and realization errors on supplied actions, never used in selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import supervision
from audit_stitch_novelty import records
from check_pool_addresses import KEYS, MEAN, score
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_closed_lengths import factors, proposals
from draw_port_stream import checked
from grade_closed_lengths import lengths
from grade_design_pool import perimeter
from predict_anonymous import trajectory
from predict_pair_readout import heads
from predict_stitch_program import digest, record_json
from predict_stitch_vertex import redraw
from score_joint_runs import effect
from score_stitch_program import parse_output
from seam_fragments import signature
from summarize_visual_mates import interval
from train_closed_lengths import close, load, project
from train_pair_readout import backbone, encode
from train_stitch_vertex import links

from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

ARMS = (
    "direct",
    "draft",
    "free",
    "late",
    "declared",
    "oracle",
    "linked_draft",
    "linked",
    "linked_oracle",
)
COMPARISONS = (
    ("free", "draft"),
    ("late", "free"),
    ("linked", "linked_draft"),
    ("linked", "free"),
    ("linked", "direct"),
    ("declared", "late"),
    ("oracle", "declared"),
    ("oracle", "free"),
    ("linked_oracle", "linked"),
)


def targets(goal, codes):
    return project(goal, factors([t if t and t[0] == "gather" else 0 for t in codes]))


def interventions(net, image, models, variants, t, entry, anon, codes):
    raw = entry["drawing"]
    if raw["status"] != "ok":
        raise ValueError("Expected valid supplied actions")
    learned = proposals(
        net, image, t, variants, models, raw, entry["rules"]["independent"]
    )
    drawings = {k: v["drawing"] for k, v in learned.items()}
    drawings["direct"] = raw
    _, k, v = encode(net, image, trajectory(t)[None], torch.tensor([len(t)]))
    idx, nxt, _, _, _, mask = links(t)
    a = idx[:, :2].flatten()
    edge = (mask.long().cumsum(0) - 1)[torch.stack([a, nxt[a]], 1)]

    def draw(xy):
        return redraw(
            raw["geometry"], t, k[0].argmax(1).tolist(), v[0], mask, (xy / 120).asinh()
        )

    src = parse_output(compact(anon), "geometry")[0]
    sizes = torch.as_tensor(lengths(src, raw["geometry"]), dtype=v.dtype)
    for m, prefix in (("free", ""), ("linked", "linked_")):
        item = learned[m]
        start = torch.tensor(item["start"])
        before = torch.tensor(item["before"])
        goal = torch.tensor(item["goal"])
        if draw(close(start, edge, before, goal)) != drawings[m]:
            raise ValueError("Draft replay mismatch")
        drawings[prefix + "draft"] = draw(start)
        drawings[prefix + "oracle"] = draw(close(start, edge, before, sizes))
        if m == "free":
            # Instructor changes only equality, gather role and multiplier here.
            drawings["declared"] = draw(
                close(start, edge, before, targets(goal, codes))
            )
    if set(drawings) != set(ARMS):
        raise ValueError("Missing intervention")
    return drawings


def summarize(rows):
    table = []
    tests = []
    for tag, group in (
        ("unseen", rows),
        ("new_order", [r for r in rows if r["novel"]]),
    ):
        if not group:
            continue
        for key, h in (
            ("all", group),
            ("other", [r for r in group if r["population"] == "other"]),
        ):
            if not h:
                continue
            for m in ARMS:
                totals = {k: sum(r["scores"][m][k] for r in h) for k in KEYS}
                for k in MEAN:
                    totals[k] = round(totals[k] / max(totals["valid"], 1))
                table.append(
                    {
                        "support": tag,
                        "n": len(group),
                        "subset": key,
                        "cases": len(h),
                        "method": m,
                        **totals,
                    }
                )
        for m, b in COMPARISONS:
            metrics = ["feasible", "clean", "joint", "blocked", "all_pass"]
            if all(r["scores"][k]["valid"] for k in (m, b) for r in group):
                metrics.extend(("over", *MEAN))
            diff = np.array(
                [
                    [r["scores"][m][k] - r["scores"][b][k] for k in metrics]
                    for r in group
                ],
                float,
            )
            for j, k in enumerate(metrics):
                if k.endswith("_ppm"):
                    diff[:, j] /= 1e6
                elif k.endswith("_um"):
                    diff[:, j] /= 1e3
            for k, z, ci in zip(metrics, diff.T, interval(diff), strict=True):
                tests.append(effect(tag, m, b, k, z, ci))
    return {"summary.csv": table, "pairs.csv": tests}


@torch.no_grad()
def run(
    feature,
    data,
    serial,
    plain,
    relations,
    receiver,
    folder,
    paired,
    given,
    audit,
    draw,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(feature, data, serial, plain, "val")
    variants, small = load(folder, cfg, plain, relations, receiver)
    models = heads(relations, plain, cfg)
    gm, gf = inputs(given, "all", "replay_unseen_actions")
    am, af = inputs(audit, "all", "audit_action_addresses")
    dm, _ = inputs(draw, "all", "draw_closed_lengths")
    src = paired / "program.val.jsonl"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or small
        or dm["small"]
        or dm["fit"] != digest(folder / "done.json")
        or not dm["paired"] == cfg["paired"] == digest(paired / "paired.json")
        or gm["program"] != digest(src)
        or am["input"] != digest(given / "protocol.json")
    ):
        raise ValueError("Incompatible diagnostic")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **am["helpers"],
                **dm["helpers"],
                **signature(
                    (
                        "grade_design_pool",
                        "draw_closed_lengths",
                        "check_pool_addresses",
                        "grade_closed_lengths",
                        "train_closed_lengths",
                        "audit_action_addresses",
                        "summarize_visual_mates",
                        "score_joint_runs",
                    )
                ),
            },
            "archives": [digest(t / "all/done.json") for t in (given, audit, draw)],
            "fit": digest(folder / "done.json"),
            "privileged": "true anonymous actions and correspondence, declared gather rules or source lengths in labelled interventions",
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, row in enumerate(records(src), 1):
        f = out / f"case_{i:03d}.json"
        if f.name not in gf:
            continue
        g = checked(given, gf, i)
        a = checked(audit, af, i)
        if row["split"] != "val" or a["input"] != gf[f.name]:
            raise ValueError("Changed input")
        obj = json.loads(target_of(row))
        anon, t, _, _, _, order, labels = supervision(obj)
        if t != supervision({**obj, "relations": [0] * len(order)})[1]:
            raise ValueError("Token leakage")
        goal = perimeter(parse_output(compact(anon), "geometry")[0])
        ops = expand(anon, [labels[j] for j in order])
        entry = g["entry"]
        drafts = interventions(
            net,
            x[i - 1 : i],
            models,
            variants,
            t,
            entry,
            anon,
            [labels[j] for j in order],
        )
        scores = {
            m: score(d, anon, ops, entry["rules"]["independent"], goal)
            for m, d in drafts.items()
        }
        d = scores["direct"]
        old = a["stats"]
        if (
            d["feasible"] != old["address"]
            or d["joint"] != old["joint"]
            or d["over"] != old["drawn_over"]
            or d["blocked"] != old["chord"] + old["direction"]
            or d["clean"] != old["clean_address"]
        ):
            raise ValueError("Failed direct replay")
        result = {
            "rank": i,
            "source": stamp,
            "input": gf[f.name],
            "audit": af[f.name],
            "population": g["population"],
            "novel": g["novel"],
            "scores": scores,
        }
        record_json(f, {**result, "drawings": drafts})
        files[f.name] = digest(f)
        rows.append(result)
        if first and len(rows) == 8:
            break
        if len(rows) % 20 == 0:
            print(len(rows), flush=True)
    if len(rows) != (8 if first else 111):
        raise ValueError("Missing case")
    finish(out, "first" if first else "all", files, summarize(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "feature",
        "data",
        "serial",
        "plain",
        "relations",
        "receiver",
        "folder",
        "paired",
        "given",
        "audit",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
