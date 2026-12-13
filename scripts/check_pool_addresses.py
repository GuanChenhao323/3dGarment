"""Check isolated and joint reach under supplied anonymous structures on unseen designs."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import supervision
from audit_direct_feasibility import solve
from audit_gather_conflicts import merge
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_design_pool import ALL, layers
from draw_port_stream import checked
from draw_scaled_worst import intervention
from grade_design_pool import PAIRS, perimeter, sizes
from minimum_seam_radius import isolated
from predict_pair_readout import heads
from predict_stitch_program import digest, record_json
from score_joint_runs import effect
from score_stitch_program import parse_output
from seam_fragments import signature
from solve_local_seam_graph import residual
from stitch_topology import structure
from summarize_visual_mates import interval
from train_pair_readout import backbone
from train_scaled_worst import scaled

from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

ARMS = (*ALL, "scaled")
KEYS = (
    "valid",
    "blocked",
    "coupled",
    "feasible",
    "clean",
    "joint",
    "all_pass",
    "over",
    "seams",
    "worst_um",
    "perim_ppm",
    "size_err_ppm",
)
COMPARISONS = (
    *PAIRS,
    ("scaled", "worst"),
    ("scaled", "seam"),
    ("scaled", "design"),
    ("scaled", "direct"),
)
MEAN = ("worst_um", "perim_ppm", "size_err_ppm")


def breakdown(feasible, rigid, errors):
    if (feasible and rigid) or (not feasible and max(errors) <= 3.0):
        raise ValueError("Contradictory bound")
    return {
        "valid": 1,
        "blocked": int(bool(rigid)),
        "coupled": int(not (rigid or feasible)),
        "feasible": feasible,
        "over": sum(int(z > 3.0) for z in errors),
        "all_pass": int(max(errors) <= 3.0),
        "seams": len(errors),
        "worst_um": round(1e3 * max(errors)),
    }


def score(d, anon, ops, rules, goal):
    if d["status"] != "ok":
        return dict.fromkeys(KEYS, 0)
    raw = d["geometry"]
    if structure(raw) != structure(anon):
        raise ValueError("Changed topology")
    p = parse_output(compact(raw), "geometry")[0]
    pred = expand(raw, rules)
    _, rigid = isolated(p, ops)
    ref, _ = solve(p, ops)
    joint = solve(p, merge(ops, pred))[0]["feasible"] if ref["feasible"] else 0
    return {
        **breakdown(ref["feasible"], rigid, [residual(p, t) for t in ops]),
        "clean": ref["cut"],
        "joint": joint,
        **sizes(perimeter(p), goal),
    }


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
    archive,
    receiver,
    folder,
    weight,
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
    variants, direct, small = layers(archive, receiver, folder, cfg, plain, relations)
    variants.update(direct=direct.vertex, scaled=scaled(folder, weight))
    models = heads(relations, plain, cfg)
    gm, gf = inputs(given, "all", "replay_unseen_actions")
    am, af = inputs(audit, "all", "audit_action_addresses")
    dm, _ = inputs(draw, "all", "draw_design_pool")
    src = paired / "program.val.jsonl"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or small
        or dm["small"]
        or dm["fits"] != [digest(t / "done.json") for t in (archive, receiver, folder)]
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
                        "draw_scaled_worst",
                        "train_scaled_worst",
                        "audit_action_addresses",
                        "summarize_visual_mates",
                        "score_joint_runs",
                    )
                ),
            },
            "archives": [digest(t / "all/done.json") for t in (given, audit, draw)],
            "scale": digest(weight / "done.json"),
            "privileged": "true anonymous actions and correspondence",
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
        drafts = intervention(
            net, x[i - 1 : i], models, variants, t, entry["drawing"], "direct"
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
        "archive",
        "receiver",
        "folder",
        "weight",
        "paired",
        "given",
        "audit",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
