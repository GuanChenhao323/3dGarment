"""Compare the same predicted plans under masked, trained and program-aware decoders."""

import argparse
import json
from pathlib import Path

import numpy as np
from beam_contour_capacity import probe
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_joint_runs import effect
from score_prefix_beam import METRICS, compare
from seam_fragments import signature
from stitch_topology import structure
from summarize_visual_mates import interval
from train_panel_counts import extract

from sewable.gen.stitch_program import compact

ARMS = ("historical", "geometry", "program")
STAGES = ("greedy", "selected", "any")
KEYS = (*METRICS, "slots", "degrees", "graph", "extra", "short")
PAIRS = (("geometry", "historical"), ("program", "historical"), ("program", "geometry"))


def assess(target, draw, plans):
    cache = {}

    def one(record, quota):
        if not record:
            if quota is not None:
                raise ValueError("Missing plan decode")
            return {a: dict.fromkeys(KEYS, 0) for a in ARMS}
        out = {}
        for arm in ARMS:
            tokens = record[arm]["actions"]
            if list(map(list, extract(tokens))) != quota:
                raise ValueError("Quota drift")
            key = tuple(tokens)
            if key not in cache:
                g = shape(tokens)
                stats = compare(g, target)
                z = probe(*g, target)
                if not stats["incidence"] <= z["graph"] <= z["degrees"] <= z["slots"]:
                    raise ValueError("Broken hierarchy")
                d = len(g[0]) - len(target[0])
                cache[key] = dict(
                    **stats,
                    slots=z["slots"],
                    degrees=z["degrees"],
                    graph=z["graph"],
                    extra=max(0, d),
                    short=max(0, -d),
                )
            out[arm] = cache[key]
        if any(
            len({v[k] for v in out.values()}) != 1
            for k in (
                "valid",
                "slots",
                "degrees",
                "extra",
                "short",
                "panels",
                "stitches",
                "both",
            )
        ):
            raise ValueError("Inconsistent budgets")
        return out

    greedy = one(draw["greedy"], plans["greedy"]["plan"])
    if (
        draw["greedy"]
        and draw["greedy"]["historical"]["actions"] != plans["greedy"]["actions"]
    ):
        raise ValueError("Old plan changed")
    beam = [one(z, p["plan"]) for z, p in zip(draw["beam"], plans["beam"], strict=True)]
    j = max(range(len(beam)), key=lambda k: plans["beam"][k]["mean"]) if beam else None
    if j != draw["pick"] or j != plans["pick"]:
        raise ValueError("Selection changed")
    selected = beam[j] if beam else one({}, None)
    best = {
        a: {
            k: (min if k in ("short", "extra") else max)(
                (v[a][k] for v in beam), default=0
            )
            for k in KEYS
        }
        for a in ARMS
    }
    return {"greedy": greedy, "selected": selected, "any": best}


def tables(rows):
    scores = []
    pairs = []
    metrics = ("graph", "incidence", "oriented", "exact")
    for tag in ("all", "seen", "unseen", "other"):
        group = [r["results"] for r in rows if tag in r["tags"]]
        if not group:
            continue
        for stage in STAGES:
            seq = [z[stage] for z in group]
            for a in ARMS:
                scores.append(
                    dict(
                        support=tag,
                        stage=stage,
                        method=a,
                        n=len(seq),
                        **{k: sum(r[a][k] for r in seq) for k in KEYS},
                    )
                )
            for a, b in PAIRS:
                dif = np.array([[r[a][k] - r[b][k] for k in metrics] for r in seq])
                for k, v, ci in zip(metrics, dif.T, interval(dif), strict=True):
                    pairs.append(dict(stage=stage, **effect(tag, a, b, k, v, ci)))
    return {"scores.csv": scores, "pairs.csv": pairs}


def run(paired, refs, grade, plans, draw, out, first):
    part = "first" if first else "all"
    _, pf = inputs(plans, "all", "beam_panel_plans")
    dm, df = inputs(draw, part, "decode_planned_stitches")
    gm, gf = inputs(grade, "all", "grade_role_amount")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and dm["paired"] == digest(paired / "paired.json")
        and dm["plans"] == digest(plans / "all/done.json")
        and gm["refs"] == digest(refs)
    ):
        raise ValueError("Source mismatch")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "score_prefix_beam",
                    "score_anonymous_beam",
                    "beam_contour_capacity",
                    "audit_sewn_order",
                    "score_joint_runs",
                    "score_coupled_images",
                    "stitch_topology",
                    "draw_port_stream",
                    "summarize_visual_mates",
                )
            ),
            "draw": digest(draw / "protocol.json"),
            "grade": digest(grade / "all/done.json"),
            "refs": gm["refs"],
            "small": dm["small"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "grade_planned_stitches")[1]
    files = {}
    rows = []
    for i, ref in enumerate(cohort(paired, refs)[112 : 120 if first else 500], 113):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            row = checked(out, pilot, i)
            if row["input"] != df[name]:
                raise ValueError("Stale pilot")
        else:
            p, d, g = checked(plans, pf, i), checked(draw, df, i), checked(grade, gf, i)
            if d["input"] != pf[name] or ref["design_id"] != g["design"]:
                raise ValueError("Case drift")
            target = structure(json.loads(ref["geometry_text"]))
            z = assess(target, d, p)
            row = {
                "rank": i,
                "input": df[name],
                "source": stamp,
                "tags": ["all", g["support"], g["gathers"]],
                "results": z,
            }
            record_json(out / name, json.loads(compact(row)))
        files[name] = digest(out / name)
        rows.append(row)
    finish(out, part, files, tables(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "refs", "grade", "plans", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
