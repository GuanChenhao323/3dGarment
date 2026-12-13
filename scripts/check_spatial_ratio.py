"""Measure request error and feasibility with supplied actions and optional true roles."""

import argparse
import json
from pathlib import Path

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
    MODES,
    context,
    estimates,
    load_cells,
    realize,
    substitute,
)
from grade_design_pool import perimeter
from grade_spatial_ratio import requests
from predict_pair_readout import heads
from predict_stitch_program import digest, read, record_json
from score_stitch_program import parse_output
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact, expand
from sewable.gen.train import target_of

ARMS = ("late", *MODES, "roles", "declared", *("given_" + m for m in MODES))


def compare_codes(rules, truth, feat, amount, c, i, before):
    plans = {
        "late": rules,
        "declared": [p if p and p[0] == "gather" else 0 for p in truth],
    }
    for prefix, base in (("", rules), ("given_", plans["declared"])):
        where = [(j, p[1]) for j, p in enumerate(base) if p]
        for m, v in estimates(feat, amount, c, i, where, before).items():
            plans[prefix + m] = substitute(base, where, v)
    plans["roles"] = [
        p if p and q and p[1] == q[1] else q
        for p, q in zip(rules, plans["given_modal"], strict=True)
    ]
    if set(plans) != set(ARMS):
        raise ValueError("Arm mismatch")
    return plans


def audit_requests(g, plans, truth, before):
    out = []
    for flag, methods in (
        (False, ("late", *MODES)),
        (True, ("roles", "declared", *("given_" + m for m in MODES))),
    ):
        # requests uses "late" to determine the donor, here it is the supplied role for the second group.
        subset = {m: plans[m] for m in methods}
        r = requests(g, {**subset, "late": plans[methods[0]]}, truth, before)
        for row in r:
            if flag:
                if not row["role"]:
                    raise ValueError("Missing supplied role")
                row.pop("late")
            row["given"] = flag
            out.append(row)
    return out


def report(rows):
    table = []
    audit = []
    for m in ARMS:
        for part in ("all", "other", "remaining"):
            g = [
                r
                for r in rows
                if part == "all" or (r["population"] == "other") == (part == "other")
            ]
            if not g:
                continue
            v = {
                "support": "unseen",
                "n": len(rows),
                "subset": part,
                "cases": len(g),
                "method": m,
            }
            for k in (
                "valid",
                "seams",
                "over",
                "all_pass",
                "feasible",
                "clean",
                "joint",
                "cut_fail",
            ):
                v[k] = sum(r["scores"][m][k] for r in g)
            table.append(v)
        given = m == "roles" or m == "declared" or m.startswith("given_")
        for s in ("modal", "other"):
            group = [
                [x for x in r["requests"] if x["given"] == given and x["subset"] == s]
                for r in rows
            ]
            ok = [x for g in group for x in g if x["role"]]
            audit.append(
                {
                    "support": "unseen",
                    "n": len(rows),
                    "subset": s,
                    "method": m,
                    "gathers": sum(map(len, group)),
                    "correct": len(ok),
                    "hits": sum(x[m]["hit"] for x in ok),
                    "error_um": sum(x[m]["error_um"] for x in ok),
                    "cases": sum(bool(g) for g in group),
                    "all_hits": sum(
                        int(bool(g) and all(x["role"] and x[m]["hit"] for x in g))
                        for g in group
                    ),
                }
            )
    return {"summary.csv": table, "requests.csv": audit}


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
    roles,
    cells,
    fit,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(feature, data, serial, plain, "val")
    variants, small = load(folder, cfg, plain, relations, receiver)
    models = heads(relations, plain, cfg)
    gm, gf = inputs(given, "all", "replay_unseen_actions")
    cm, cf = inputs(check, "all", "check_panel_vectors")
    rm, rf = inputs(roles, "all", "ablate_vector_rules")
    amount, c, short, roster = load_cells(
        feature, cells, cfg, fit, plain, relations, False
    )
    if short or rm["source"] != digest(check / "all/done.json"):
        raise ValueError("Role mismatch")
    src = paired / "program.val.jsonl"
    if (
        small
        or not out.resolve().is_relative_to(Path.home().resolve())
        or cm["fit"] != digest(folder / "done.json")
        or gm["program"] != digest(src)
        or cm["archives"][0] != digest(given / "all/done.json")
        or cfg["paired"] != digest(paired / "paired.json")
    ):
        raise ValueError("Mismatched experiments")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **rm["helpers"],
                **read(fit / "protocol.json")["helpers"],
                **signature(
                    (
                        "ablate_vector_rules",
                        "draw_spatial_ratio",
                        "grade_spatial_ratio",
                        "compare_visible_repairs",
                    )
                ),
            },
            "source": digest(roles / "all/done.json"),
            "val": roster,
            "fit": digest(fit / "done.json"),
            "scope": "supplied structures and privileged substitutions",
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
        if row["split"] != "val" or a["input"] != gf[f.name]:
            raise ValueError("Split")
        anon, t, _, _, _, order, labels = supervision(json.loads(target_of(row)))
        truth = [labels[j] for j in order]
        goal = perimeter(parse_output(compact(anon), "geometry")[0])
        ops = expand(anon, truth)

        role = checked(roles, rf, i)
        if role["input"] != cf[f.name]:
            raise ValueError("Wrong controls")
        image = x[i - 1 : i]
        entry = g["entry"]
        pred = entry["rules"]["independent"]
        z = proposals(net, image, t, variants, models, entry["drawing"], pred)["free"]
        feat, state = context(net, image, t, models)
        plans = compare_codes(pred, truth, feat, amount, c, i, z["before"])
        drafts = realize(t, state, z, plans)
        audit = audit_requests(anon, plans, ops, z["before"])
        scores = {}
        for m, d in drafts.items():
            old = {
                "late": "pred",
                "roles": "roles",
                "given_modal": "modal",
                "declared": "declared",
            }.get(m)
            if old:
                if d != role["drawings"][old] or plans[m] != role["plans"][old]:
                    raise ValueError("Failed replay")
                scores[m] = role["scores"][old]
            else:
                scores[m] = {**score(d, anon, ops, plans[m], goal), **bounds(d, ops)}
        result = {
            "rank": i,
            "source": stamp,
            "input": rf[f.name],
            "population": a["population"],
            "scores": scores,
            "requests": audit,
        }
        record_json(f, {**result, "drawings": drafts, "plans": plans})
        files[f.name] = digest(f)
        rows.append(result)
        if first and len(rows) == 8:
            break
        if len(rows) % 20 == 0:
            print(len(rows), flush=True)
    if len(rows) != (8 if first else 111):
        raise ValueError("Missing cases")
    finish(out, "first" if first else "all", files, report(rows))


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
        "roles",
        "cells",
        "fit",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
