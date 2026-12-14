"""Cross one scalar design hint at closure and projection on frozen free-form generations."""

import argparse
import json
from collections import Counter
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from intervene_matched_ratios import replace
from predict_pair_readout import heads
from predict_receiver import solve
from predict_stitch_program import digest, record_json
from score_coupled_images import cohort
from score_stitch_program import reference
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load

from sewable.gen.stitch_program import compact

METHODS = (
    "original",
    "before",
    "after",
    "both",
    "shift",
    "constant",
    "pooled",
    "address",
)


def common(values):
    votes = Counter(
        Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        for x in values
    )
    if not votes:
        return 1.1
    if min(votes) < Decimal("1.10") or max(votes) > 3:
        raise ValueError("Ratio range")
    return float(min(votes, key=lambda x: (-votes[x], x)))


def scalar(ref):
    return common(
        c.args["r"] for c in reference(ref)[1].constraints if c.type == "gather"
    )


def plans(stitches, base, ops, actual, shift):
    def fill(x):
        return [[t[0], t[1], x] if t else 0 for t in base]

    addr, _ = replace(stitches, base, ops)
    r = fill(actual)
    answer = {
        "original": (base, base),
        "before": (r, base),
        "after": (base, r),
        "both": (r, r),
    }
    for k, v in (
        ("shift", fill(shift)),
        ("constant", fill(1.1)),
        ("pooled", fill(common(x[2] for x in base if x))),
        ("address", addr["amount"]),
    ):
        answer[k] = (v, v)
    for stage in answer.values():
        if any(
            (a[:2] if a else 0) != (b[:2] if b else 0)
            for codes in stage
            for a, b in zip(base, codes, strict=True)
        ):
            raise ValueError("Changed roles")
    return answer


@torch.no_grad()
def generate(d, g, actual, shift, ctx):
    e = d["entry"]
    if e["status"] != "ok":
        if not g["scores"]["learned"]["generation_rejected"]:
            raise ValueError("Not an empty beam")
        return {}
    i = d["rank"]
    net, x, cls, vec = ctx
    seq = d["beam"][d["pick"]]["actions"]
    owner = e["owners"]["learned"]
    old = e["drafts"][owner]
    before = g["proof"][owner]["initial"]["ops"]
    policy = plans(
        old["geometry"]["stitches"], e["rules"]["learned"], before, actual, shift
    )
    drawings = {}
    solves = {}
    route = {}
    used = {}
    unique = {}
    for m in METHODS:
        early, late = policy[m]
        key = used.setdefault(compact(early), m)
        if key not in drawings:
            proposal = proposals(net, x[i - 1 : i], seq, vec, cls, e["raw"], early)[
                "late"
            ]
            draft = json.loads(compact(proposal["drawing"]))
            if compact(proposal["vectors"]) != compact(e["vectors"]) or (
                m == "original" and draft != old
            ):
                raise ValueError("Changed base geometry")
            if (
                draft["status"] == "ok"
                and draft["geometry"]["stitches"] != old["geometry"]["stitches"]
            ):
                raise ValueError("Changed generated links")
            drawings[key] = draft
        path = unique.setdefault((key, compact(late)), m)
        route[m] = [key, path]
        if path in solves:
            continue
        draw = drawings[key]
        step = (
            solve(draw, {"independent": late})["independent"]
            if draw["status"] == "ok"
            else {"status": "generation_rejected"}
        )
        if m == "original" and compact(step) != compact(e["steps"][owner]):
            raise ValueError("Changed projection")
        solves[path] = step
    return {
        "design": actual,
        "shifted": shift,
        "policies": policy,
        "drawings": drawings,
        "solutions": solves,
        "route": route,
    }


def run(
    features,
    data,
    serial,
    plain,
    relations,
    fit,
    weights,
    paired,
    refs,
    draw,
    grade,
    out,
    first,
):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    vec, small = load(weights, cfg, plain, relations, fit)
    ctx = net, x, heads(relations, plain, cfg), vec
    dm, df = inputs(draw, "all", "draw_role_amount")
    gm, gf = inputs(grade, "all", "grade_role_amount")
    if (
        small
        or cfg["pilot"]
        or not out.resolve().is_relative_to(Path.home().resolve())
        or dm["paired"] != digest(paired / "paired.json")
        or cfg["paired"] != dm["paired"]
        or gm["source"] != digest(draw / "all/done.json")
        or gm["refs"] != digest(refs)
        or dm["weights"][:4]
        != [digest(p / "done.json") for p in (plain, relations, fit, weights)]
    ):
        raise ValueError("Different drawings or model")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *dm["helpers"],
                    "draw_panel_vectors",
                    "intervene_matched_ratios",
                    "score_coupled_images",
                    "score_stitch_program",
                    "draw_role_amount",
                )
            ),
            "sources": [digest(p / "all/done.json") for p in (draw, grade)],
            "refs": gm["refs"],
            "paired": dm["paired"],
            "offset": 194,
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "draw_design_scalar")[1]
    cases = cohort(paired, refs)[112:]
    if len(cases) != 388:
        raise ValueError("Development only")
    files = {}
    for j, ref in enumerate(cases[: 8 if first else 388]):
        i = 113 + j
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            checked(out, pilot, i)
        else:
            d = checked(draw, df, i)
            g = checked(grade, gf, i)
            if g["design"] != ref["design_id"] or g["input"] != df[name]:
                raise ValueError("Wrong image")
            result = generate(d, g, scalar(ref), scalar(cases[(j + 194) % 388]), ctx)
            record_json(
                out / name,
                json.loads(
                    compact(
                        {
                            "rank": i,
                            "source": stamp,
                            "input": [df[name], gf[name]],
                            "result": result,
                        }
                    )
                ),
            )
        files[name] = digest(out / name)
        if i % 20 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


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
        "paired",
        "refs",
        "draw",
        "grade",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
