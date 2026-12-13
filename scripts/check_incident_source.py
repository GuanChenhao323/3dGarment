"""Privileged source compatibility for the same frozen incident predictors."""

import argparse
import json
from pathlib import Path

import torch
from anonymous_pattern import supervision
from audit_instruction_conflicts import geometry, policies
from audit_stitch_novelty import records
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_incident_rules import proposals
from draw_port_stream import checked
from grade_incident_rules import local_counts
from minimum_seam_radius import individual
from predict_stitch_program import digest, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from train_incident_rules import ARMS, load
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

ALL = ("direct", *ARMS)


def count(stats):
    m = stats["marks"]
    return {
        "reference": m["declared"],
        "joint": m["predicted"],
        "need_role": m["declared"] - m["amount_ease"],
        "need_amount": m["declared"] - m["role_ease"],
        "need_ease": m["declared"] - m["amount_role"],
        "isolated": int(m["declared"] and any(stats["needed"].values())),
    }


def evaluate(g, raw, truth, plans, prior):
    p = parse_output(compact(g), "geometry")[0]
    boxes = [
        tuple(individual(p.edge(k), 10.00001)[1] for k in pair(*op[1:3]))
        for op in truth
    ]
    out = {}
    for m in ALL:
        ops = expand(raw, plans[m])
        data = geometry(p, truth, policies(truth, ops), prior["marks"]["declared"])
        if m == "direct" and data != prior:
            raise ValueError("Changed source audit")
        out[m] = {**count(data), **local_counts(truth, ops, boxes)}
    return out


def summarize(rows):
    results = []
    for subset in ("other", "remaining"):
        h = [
            r["scores"]
            for r in rows
            if (r["population"] == "other") == (subset == "other")
        ]
        if not h:
            continue
        for m in ALL:
            delta = [r[m]["joint"] - r["local"]["joint"] for r in h]
            results.append(
                {
                    "support": "unseen",
                    "n": len(rows),
                    "subset": subset,
                    "cases": len(h),
                    "method": m,
                    **{k: sum(r[m][k] for r in h) for k in h[0][m]},
                    "gain_vs_local": delta.count(1),
                    "loss_vs_local": delta.count(-1),
                }
            )
    return results


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    paired,
    replay,
    audit,
    blind,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    models, small = load(fit, cfg, plain, relations)
    part = "first" if first else "all"
    n = 8 if first else 111
    pm, pf = inputs(replay, part, "replay_unseen_actions")
    cm, cf = inputs(audit, part, "audit_instruction_conflicts")
    bm, _ = inputs(blind, "all", "draw_incident_rules")
    src = paired / "program.val.jsonl"
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or small
        or bm["fit"] != digest(fit / "done.json")
        or bm["paired"] != digest(paired / "paired.json")
        or cm["parents"][0] != digest(replay / "protocol.json")
        or not pm["program"] == cm["program"] == digest(src)
    ):
        raise ValueError("Changed cohort")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **bm["helpers"],
                **cm["helpers"],
                **signature(
                    (
                        "grade_incident_rules",
                        "audit_instruction_conflicts",
                        "draw_incident_rules",
                    )
                ),
            },
            "parents": [digest(d / "protocol.json") for d in (replay, audit)],
            "blind": digest(blind / "all/done.json"),
            "privileged": "true actions before predicting, original outlines and references only in evaluator",
        },
    )
    stamp = digest(out / "protocol.json")
    dst = {}
    rows = []
    for i, item in enumerate(records(src), 1):
        f = out / f"case_{i:03d}.json"
        if f.name not in cf:
            continue
        r = checked(replay, pf, i)
        a = checked(audit, cf, i)
        if (
            item["split"] != "val"
            or a["input"] != pf[f.name]
            or a["population"] != r["population"]
        ):
            raise ValueError("Unpaired design")
        obj = json.loads(target_of(item))
        seq = supervision({**obj, "relations": [0] * len(obj["stitches"])})[1]
        plans = proposals(net, x[i - 1 : i], seq, models, "ok")
        plans["direct"] = r["entry"]["rules"]["independent"]
        g, checked_seq, _, _, _, order, codes = supervision(obj)
        if checked_seq != seq:
            raise ValueError("Labels revealed")
        truth = expand(g, [codes[j] for j in order])
        scores = evaluate(
            g, r["entry"]["drawing"]["geometry"], truth, plans, a["geometry"]["source"]
        )
        rec = {
            "rank": i,
            "source": stamp,
            "audit": cf[f.name],
            "population": r["population"],
            "scores": scores,
        }
        record_json(f, {**rec, "rules": plans})
        dst[f.name] = digest(f)
        rows.append(rec)
        if len(rows) % 20 == 0:
            print(len(rows), flush=True)
    if len(rows) != n:
        raise ValueError("Lost designs")
    finish(out, part, dst, {"summary.csv": summarize(rows)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "paired",
        "replay",
        "audit",
        "blind",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
