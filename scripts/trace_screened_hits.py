"""Reference-selected structural hits. Never read these results during generation."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_fragment_votes import render
from draw_port_stream import checked
from grade_direct_control import aggregate
from grade_port_stream import FIELDS, RULES, evaluate
from predict_pair_readout import heads
from predict_receiver import load as receivers
from predict_stitch_program import digest, record_json
from score_anonymous_beam import shape
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from stitch_topology import contour_key, structure
from train_pair_readout import backbone
from train_panel_vectors import load as vectors
from train_signed_feed import load

from sewable.gen.stitch_program import compact

ROOTS = (
    "screen_connected_panels",
    "score_screened_panels",
    "draw_connected_comparison",
)


def trace(i, ref, screen, grade, ctx):
    target = contour_key(*structure(json.loads(ref["geometry_text"])))
    result = {}
    for m in ("novel", "mask"):
        ids = grade["results"][m]["hits"]
        if not ids:
            continue
        (j,) = ids
        t = screen[m]["beam"][j]["actions"]
        if not grade["unseen"] or contour_key(*shape(t)) != target:
            raise ValueError("Wrong target selection")
        e = json.loads(compact(render(ctx, i, t)))
        z, details = evaluate(
            ref,
            target,
            reference(ref),
            {"drawing": e["drawing"], "solutions": dict.fromkeys(RULES, e["solution"])},
            1,
        )
        result[m] = {
            "index": j,
            "entry": e,
            "proof": details,
            "stats": z["program"],
            "before": z["raw"],
        }
    return result


def report(seq):
    table = []
    for m in ("novel", "mask"):
        rs = [r[m] for r in seq if m in r]
        if rs:
            table.append(
                {
                    "support": "oracle",
                    "method": m,
                    "n": len(rs),
                    **{
                        "raw_" + k: sum(r["before"][k] for r in rs)
                        for k in ("valid", "complete", "matched", "over", "cut_fail")
                    },
                    **aggregate([r["stats"] for r in rs], FIELDS),
                }
            )
    return {"closure.csv": table}


@torch.no_grad()
def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    model,
    paired,
    refs,
    roots,
    out,
    first,
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta, locks = zip(
        *(inputs(p, "all", m) for p, m in zip(roots, ROOTS, strict=True)), strict=True
    )
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = vectors(weights, cfg, plain, relations, fit)
    head = load(model, cfg, plain, relations)
    ctx = (
        net,
        x,
        heads(relations, plain, cfg),
        recv["independent"],
        vec,
        {"separate": head["separate"]},
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or short
        or small
        or not cfg["paired"]
        == meta[0]["paired"]
        == meta[2]["paired"]
        == digest(paired / "paired.json")
        or meta[1]["inputs"][-1] != digest(roots[0] / "protocol.json")
        or meta[1]["refs"] != digest(refs)
        or meta[2]["models"][:3]
        != [digest(p / "done.json") for p in (fit, weights, model)]
    ):
        raise ValueError("Different archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "refs": digest(refs),
            "privileged": True,
            "helpers": {
                **meta[2]["helpers"],
                **meta[1]["helpers"],
                **signature(
                    (
                        *ROOTS,
                        "grade_port_stream",
                        "grade_direct_control",
                        "run_free_boundary",
                        "score_stitch_vertex",
                        "score_stitch_program",
                    )
                ),
            },
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "trace_screened_hits")[1]
    rows = []
    files = {}
    for i, ref in enumerate(cohort(paired, refs), 1):
        f = f"case_{i:03d}.json"
        b = checked(roots[1], locks[1], i)
        if not any(b["results"][m]["hits"] for m in ("novel", "mask")):
            continue
        a = checked(roots[0], locks[0], i)
        if b["input"][2] != locks[0][f]:
            raise ValueError("Wrong shortlist")
        result = trace(i, ref, a, b, ctx)
        row = {
            "source": stamp,
            "input": [h[f] for h in locks[:2]],
            "rank": i,
            "results": result,
        }
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        if f in pilot and files[f] != pilot[f]:
            raise ValueError("Pilot changed")
        rows.append(result)
        print("traced", len(rows), flush=True)
        if first and len(rows) == 2:
            break
    if not rows:
        raise ValueError("No hits")
    finish(out, "first" if first else "all", files, report(rows))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "weights",
        "model",
        "paired",
        "refs",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
