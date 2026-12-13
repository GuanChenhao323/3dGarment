"""Trace the highest ranked exact graph in each sealed splice pool. Privileged selection only."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from draw_signed_feed import readouts
from grade_port_stream import RULES, evaluate
from intervene_open_gathers import interventions
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_live_address import cohorts
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from train_pair_readout import backbone
from train_panel_vectors import load as vectors
from train_signed_feed import load

from sewable.gen.stitch_program import compact


def trace(i, ref, t, ctx):
    net, x, cls, recv, vec, model = ctx
    img = x[i - 1 : i]
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    truth = reference(ref)
    raw = render_choice(net, img, cls, recv, t, i, 1.1)["drawing"]
    rules = (
        readouts(net, img, t, cls, model)["separate"][0]
        if raw["status"] == "ok"
        else []
    )

    def check(codes):
        z = proposals(net, img, t, vec, cls, raw, codes)["late"]
        d = z["drawing"]
        ev = solve(d, {"independent": codes})["independent"]
        stats, tr = evaluate(
            ref, target, truth, {"drawing": d, "solutions": dict.fromkeys(RULES, ev)}, 1
        )
        return {
            "drawing": d,
            "rules": codes,
            "solution": ev,
            "proof": tr,
            "stats": stats["program"],
        }, z.get("vectors")

    q, v = check(rules)
    result = {"separate": q}
    if q["stats"]["complete"]:
        codes = interventions(
            q["drawing"]["geometry"]["stitches"],
            rules,
            json.loads(compact(q["proof"]["initial"]["ops"])),
        )["both"]
        result["reference"], after = check(codes)
        if v != after:
            raise ValueError("Changed raw vectors")
    return result


def report(rows):
    table = []
    groups = [(tag, "all", g, len(g)) for tag, g in cohorts(rows)]
    hard = [r for r in rows if r["unseen"] and r["population"] == "other"]
    groups.append(("unseen_other", "novel", [r for r in hard if r["novel"]], len(hard)))
    for tag, sub, group, n in groups:
        for k in ("separate", "reference"):
            for budget in (8, 64):
                a = [
                    r["results"][k]["stats"]
                    for r in group
                    if k in r["results"] and r["position"] <= budget
                ]
                table.append(
                    {
                        "support": tag,
                        "subset": sub,
                        "method": k,
                        "n": n,
                        "eligible": len(group),
                        "budget": budget,
                        "selected": len(a),
                        **{
                            s: sum(z[s] for z in a)
                            for s in (
                                "valid",
                                "complete",
                                "matched",
                                "over",
                                "t2",
                                "verified",
                                "exact_verified",
                                "t1_fail",
                                "post_complete",
                            )
                        },
                    }
                )
    return table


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
    pred,
    score,
    paired,
    refs,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = vectors(prior, cfg, plain, relations, fit)
    model = load(trained, cfg, plain, relations)
    ctx = (
        net,
        x,
        heads(relations, plain, cfg),
        recv["independent"],
        vec,
        {"separate": model["separate"]},
    )
    pm, pf = inputs(pred, "all", "predict_panel_splices")
    sm, sf = inputs(score, "all", "score_panel_splices")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or small
        or short
        or sm["pred"] != digest(pred / "all/done.json")
        or pm["model"] != digest(plain / "done.json")
        or not cfg["paired"] == pm["paired"] == digest(paired / "paired.json")
    ):
        raise ValueError("Wrong source")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **sm["helpers"],
                **signature(
                    (
                        "grade_port_stream",
                        "score_panel_splices",
                        "predict_panel_splices",
                        "intervene_open_gathers",
                        "draw_panel_vectors",
                        "predict_receiver",
                        "train_signed_feed",
                        "draw_signed_feed",
                        "draw_prefix_beam",
                    )
                ),
            },
            "scores": digest(score / "all/done.json"),
            "refs": digest(refs),
            "weights": [digest(d / "done.json") for d in (fit, prior, trained)],
        },
    )
    stamp = digest(out / "protocol.json")
    rows = []
    files = {}
    count = 0
    for i, ref in enumerate(cohort(paired, refs), 1):
        f = f"case_{i:03d}.json"
        g = checked(score, sf, i)
        p = checked(pred, pf, i)
        if g["input"] != pf[f]:
            raise ValueError("Changed link")
        j = next((j for j in g["order"] if g["individual"][j]["exact"]), None)
        position = g["order"].index(j) + 1 if j is not None else 0
        if bool(position) != bool(g["scores"]["pool"]["any"]["exact"]) or bool(
            0 < position <= 8
        ) != bool(g["scores"]["ranked"]["any"]["exact"]):
            raise ValueError("Inconsistent order")
        result = {} if not position else trace(i, ref, p["beam"][j]["actions"], ctx)
        row = {
            "rank": i,
            "source": stamp,
            "input": sf[f],
            "position": position,
            "index": j,
            "results": result,
            **{k: g[k] for k in ("population", "unseen", "novel")},
        }
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        rows.append(row)
        if result:
            count += 1
            if count % 10 == 0:
                print(count, flush=True)
            if first and count == 3:
                break
    if not first and (len(rows) != 500 or count != 50):
        raise ValueError("Missing cases")
    finish(
        out,
        "first" if first else "all",
        files,
        None if first else {"geometry.csv": report(rows)},
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "trained",
        "pred",
        "score",
        "paired",
        "refs",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
