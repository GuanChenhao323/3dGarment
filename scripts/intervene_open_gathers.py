"""Privileged gather interventions on the complete Open selections only."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_exposed_vectors import setup
from draw_live_address import selected
from draw_panel_vectors import proposals
from draw_port_stream import checked
from draw_prefix_beam import render_choice
from evaluate_open_guidance import METHODS
from grade_port_stream import RULES, evaluate
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure

from sewable.gen.stitch_program import compact

POLICIES = ("original", "amount", "role", "both")


def interventions(stitches, rules, ops):
    ref = {pair(*o[1:3]): o for o in ops}
    if len(stitches) != len(ref):
        raise ValueError("Incomplete transfer")
    result = {k: [] for k in POLICIES}
    for (a, b, _), c in zip(stitches, rules, strict=True):
        op = ref[pair(a, b)]
        truth = 0
        role = 0
        amount = c
        if op[0] == "gather":
            donor = [a, b].index(op[1])
            truth = ["gather", donor, op[3]]
            role = ["gather", donor, c[2] if c else 1.1]
            if c and c[1] == donor:
                amount = truth
        for k, v in zip(POLICIES, (c, amount, role, truth), strict=True):
            result[k].append(v)
    return result


def intervene(i, ctx, p, orig, ref, m):
    net, x, cls, layer, old, new = ctx
    img = x[i - 1 : i]
    tokens = selected(p["open"])
    raw = render_choice(net, img, cls, layer, tokens, i, 1.1)
    if raw["rules"]["independent"] != orig["rules"]:
        raise ValueError("Rule drift")
    prior = orig["draw"][m]["drawing"]
    plans = interventions(
        prior["geometry"]["stitches"], orig["rules"], orig["proof"][m]["initial"]["ops"]
    )
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    exact = int(contour_key(*structure(prior["geometry"])) == target)
    result = {}
    for k, codes in plans.items():
        d = proposals(
            net, img, tokens, old if m == "teacher" else new, cls, raw["drawing"], codes
        )["late"]["drawing"]
        ev = solve(d, {"independent": codes})["independent"]
        stats, tr = evaluate(
            ref,
            target,
            reference(ref),
            {"drawing": d, "solutions": dict.fromkeys(RULES, ev)},
            exact,
        )
        if k == "original" and (
            d != prior
            or any(
                orig["scores"][m][key] != val for key, val in stats["program"].items()
            )
        ):
            raise ValueError("Changed original")
        result[k] = {
            "drawing": d,
            "rules": codes,
            "step": ev,
            "trace": tr,
            "scores": stats["program"],
        }
    return result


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
    late,
    paired,
    refs,
    out,
):
    ctx = setup(features, data, serial, plain, relations, fit, prior, trained)
    _, pf = inputs(pred, "all", "guide_openings")
    meta, lf = inputs(late, "all", "evaluate_open_guidance")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["paired"] != digest(paired / "paired.json")
        or meta["fit"] != digest(trained / "done.json")
        or meta["pred"] != digest(pred / "all/done.json")
    ):
        raise ValueError("Different inputs")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **meta["helpers"],
                **signature(("evaluate_open_guidance", "compare_visible_repairs")),
            },
            "late": digest(late / "all/done.json"),
            "refs": digest(refs),
        },
    )
    stamp = digest(out / "protocol.json")
    refs_ = cohort(paired, refs)
    rows = []
    sealed = {}
    for name in sorted(f for f in lf if f.startswith("case_")):
        i = int(name[5:8])
        orig = checked(late, lf, i)
        p = checked(pred, pf, i)
        if orig["pred"] != pf[name]:
            raise ValueError("Wrong path")
        measures = {
            m: intervene(i, ctx, p, orig, refs_[i - 1], m)
            for m in METHODS
            if orig["scores"][m]["complete"]
        }
        record_json(
            out / name,
            json.loads(
                compact(
                    {"source": stamp, "rank": i, "input": lf[name], "results": measures}
                )
            ),
        )
        sealed[name] = digest(out / name)
        rows.append(measures)
    if len(rows) != 93:
        raise ValueError("Missing rows")
    table = []
    for m in METHODS:
        for k in POLICIES:
            seq = [r[m][k]["scores"] for r in rows if m in r]
            table.append(
                {
                    "support": "unseen_other",
                    "method": m,
                    "policy": k,
                    "n": len(rows),
                    "eligible": len(seq),
                    **{
                        f: sum(v[f] for v in seq)
                        for f in (
                            "valid",
                            "matched",
                            "complete",
                            "over",
                            "t1_fail",
                            "t2",
                            "verified",
                            "exact_verified",
                        )
                    },
                }
            )
    finish(out, "all", sealed, {"diagnostic.csv": table})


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
        "late",
        "paired",
        "refs",
        "out",
    ):
        ap.add_argument(k, type=Path)
    run(**vars(ap.parse_args()))
