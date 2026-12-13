"""Pool inverse-ratio laws at supplied directed gathers under several grouping assumptions."""

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import supervision
from audit_stitch_novelty import records
from check_panel_vectors import bounds
from check_pool_addresses import score
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_spatial_ratio import (
    context,
    load_cells,
    realize,
    substitute,
)
from grade_design_pool import perimeter
from predict_pair_readout import heads
from predict_stitch_program import digest, record_json
from probe_gather_sources import rows_of
from score_joint_runs import effect
from score_stitch_program import parse_output
from seam_fragments import signature
from summarize_visual_mates import interval
from train_inverse_gather import choose
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

ARMS = ("solo", "neighbor", "call", "section", "value", "shuffle", "declared")


def partition(keys):
    groups = defaultdict(list)
    for j, k in enumerate(keys):
        groups[k].append(j)
    return list(groups.values())


def adjacent(obj, where):
    n = {p["name"]: len(p["edges"]) for p in obj["panels"]}
    lut = {}
    labels = list(range(len(where)))
    for i, (j, d) in enumerate(where):
        s = obj["stitches"][j]
        for side in (0, 1):
            panel, k = s[d ^ side]
            for v in (k, (k + 1) % n[panel]):
                other = lut.setdefault((side, panel, v), i)
                a, b = labels[i], labels[other]
                if a != b:
                    labels = [a if l == b else l for l in labels]
    return partition(labels)


def assignments(obj, where, meta, rank):
    if [(v["index"], v["side"]) for v in meta] != where:
        raise ValueError("Address mismatch")
    values = [round(v["ratio"], 6) for v in meta]
    calls = [v["call"] for v in meta]
    groups = partition(values)
    rng = np.random.default_rng(1212 + rank)
    perm = rng.permutation(len(where)).tolist()
    return {
        "solo": partition(range(len(where))),
        "neighbor": adjacent(obj, where),
        "call": partition(calls),
        "section": partition(list(zip(calls, values, strict=True))),
        "value": groups,
        "shuffle": [[perm[j] for j in g] for g in groups],
    }


def pooled(prob, donors, groups):
    if sorted(j for g in groups for j in g) != list(range(len(donors))) or len(
        prob
    ) != len(donors):
        raise ValueError("Partition")
    values = [None] * len(donors)
    for group in groups:
        p = np.asarray(prob[group], float).mean(0)
        d = max(donors[i] for i in group)
        ratio = max(1.1, choose(p, d)["window"])
        for i in group:
            values[i] = ratio
    return values


def links(groups):
    return {tuple(sorted(p)) for g in groups for p in combinations(g, 2)}


def compare(groups, truth, plans, donors):
    graph = links(groups)
    ref = links(truth)
    correct = len(graph & ref)
    return {
        "groups": len(groups),
        "pairs": len(graph),
        "true_pairs": len(ref),
        "tp": correct,
        "conflicts": len(graph) - correct,
        "shared": sum(len(g) for g in groups if len(g) > 1),
        "different_length": sum(
            int(abs(donors[i] - donors[j]) > 3) for i, j in graph & ref
        ),
        "predicted_ties": sum(
            int(abs(1 / plans[i] - 1 / plans[j]) < 1e-8) for i, j in ref
        ),
    }


def summarize(rows):
    table = []
    pairs = []
    for s in ("all", "other", "remaining"):
        g = [
            r
            for r in rows
            if s == "all" or (r["population"] == "other") == (s == "other")
        ]
        if not g:
            continue
        for m in ARMS:
            d = [r["stats"][m] for r in g]
            table.append(
                {
                    "n": len(rows),
                    "subset": s,
                    "cases": len(g),
                    "method": m,
                    **{k: sum(z[k] for z in d) for k in d[0]},
                }
            )
        if s == "other" and len(rows) == 111:
            keys = (
                "hits",
                "all_hits",
                "feasible",
                "clean",
                "joint",
                "over",
                "cut_fail",
            )
            for m, b in [
                ("value", "solo"),
                ("value", "shuffle"),
                ("neighbor", "solo"),
                ("section", "solo"),
                ("call", "solo"),
            ]:
                delta = np.asarray(
                    [[r["stats"][m][k] - r["stats"][b][k] for k in keys] for r in g],
                    float,
                )
                for k, z, ci in zip(keys, delta.T, interval(delta), strict=True):
                    pairs.append({**effect("unseen", m, b, k, z, ci), "subset": s})
    return {"summary.csv": table, **({"paired.csv": pairs} if pairs else {})}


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
    check,
    cells,
    fit,
    harvest,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(feature, data, serial, plain, "val")
    variants, small = load(folder, cfg, plain, relations, receiver)
    models = heads(relations, plain, cfg)
    gm, gf = inputs(given, "all", "replay_unseen_actions")
    cm, cf = inputs(check, "all", "check_spatial_ratio")
    amount, c, short, roster = load_cells(
        feature, cells, cfg, fit, plain, relations, False
    )
    src = paired / "program.val.jsonl"
    if (
        small
        or short
        or not out.resolve().is_relative_to(Path.home().resolve())
        or cm["fit"] != digest(fit / "done.json")
        or cm["val"] != roster
        or gm["program"] != digest(src)
        or cfg["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Mismatched experiments")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **cm["helpers"],
                **signature(("check_spatial_ratio", "probe_gather_sources")),
            },
            "inputs": [digest(d / "all/done.json") for d in (check, given)],
            "vectors": digest(folder / "done.json"),
            "scope": "given actions and gather roles, privileged groups for call, section, value, shuffle",
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    rows = []
    for i, row in enumerate(records(src), 1):
        f = out / f"case_{i:03d}.json"
        if f.name not in cf:
            continue
        g = checked(given, gf, i)
        a = checked(check, cf, i)
        if row["split"] != "val":
            raise ValueError("Split")
        obj = json.loads(target_of(row))
        anon, t, _, _, _, order, labels = supervision(obj)
        truth = [labels[j] for j in order]
        goal = perimeter(parse_output(compact(anon), "geometry")[0])
        ops = expand(anon, truth)
        source, meta = rows_of(row, harvest)
        roles = [p if p and p[0] == "gather" else 0 for p in truth]
        where = [(j, p[1]) for j, p in enumerate(roles) if p]
        groups = assignments(anon, where, meta, i)
        image = x[i - 1 : i]
        entry = g["entry"]
        z = proposals(
            net,
            image,
            t,
            variants,
            models,
            entry["drawing"],
            entry["rules"]["independent"],
        )["free"]
        (features, mean), state = context(net, image, t, models)
        donors = [z["before"][j][d] for j, d in where]
        prob = []
        if where:
            h = torch.stack([features[j, d] for j, d in where])
            prob = (
                amount["common"](
                    h,
                    mean[None],
                    c[i - 1 : i],
                    torch.zeros(len(where), dtype=torch.long),
                    "common",
                )
                .softmax(1)
                .numpy()
            )
        plans = {
            m: substitute(roles, where, pooled(prob, donors, v))
            for m, v in groups.items()
        }
        plans["declared"] = roles
        drafts = realize(t, state, z, plans)
        scores = {}
        stats = {}
        for m, d in drafts.items():
            old = {"solo": "given_common", "declared": "declared"}.get(m)
            if old:
                if d != a["drawings"][old] or plans[m] != a["plans"][old]:
                    raise ValueError("Failed replay")
                scores[m] = a["scores"][old]
            else:
                same = next((k for k in scores if plans[k] == plans[m]), None)
                if same:
                    scores[m] = scores[same]
                else:
                    scores[m] = {
                        **score(d, anon, ops, plans[m], goal),
                        **bounds(d, ops),
                    }
            values = [plans[m][j][2] for j, _ in where]
            err = [
                D * abs(1 / values[k] - 1 / roles[j][2])
                for k, ((j, _), D) in enumerate(zip(where, donors, strict=True))
                if round(roles[j][2], 5) != 1.10
            ]
            stats[m] = {
                **{
                    k: scores[m][k]
                    for k in (
                        "valid",
                        "over",
                        "seams",
                        "all_pass",
                        "feasible",
                        "clean",
                        "joint",
                        "cut_fail",
                    )
                },
                "requests": len(err),
                "hits": sum(int(e <= 3.0) for e in err),
                "all_hits": int(bool(err) and max(err) <= 3),
                "error_um": round(sum(err) * 1000),
                **compare(
                    groups.get(m, groups["value"]), groups["value"], values, donors
                ),
            }
        result = {
            "rank": i,
            "source": stamp,
            "input": cf[f.name],
            "archive": digest(source),
            "population": a["population"],
            "stats": stats,
        }
        record_json(f, {**result, "drawings": drafts, "plans": plans, "groups": groups})
        files[f.name] = digest(f)
        rows.append(result)
        if first and len(rows) == 8:
            break
        if len(rows) % 20 == 0:
            print(len(rows), flush=True)
    if len(rows) != (8 if first else 111):
        raise ValueError("Missing cases")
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
        "check",
        "cells",
        "fit",
        "harvest",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
