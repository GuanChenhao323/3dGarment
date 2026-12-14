"""Blind free closure and rule exchange on identical planned action histories."""

import argparse
import json
from pathlib import Path

import torch
from anonymous_pattern import START, context, decode_rule
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_panel_vectors import proposals
from draw_port_stream import checked
from predict_pair_readout import heads
from predict_receiver import solve
from predict_serial_plain import render
from predict_stitch_program import digest, record_json
from prepare_anonymous import measured
from seam_fragments import signature
from train_pair_readout import backbone
from train_panel_vectors import load as vectors
from train_planned_stitches import ARMS, aligned, assignment, load

from sewable.gen.stitch_program import compact


def read_program(net, x, t):
    state = torch.tensor(context(t))[:, :3]
    _, h, _ = net.step(
        net.image(x),
        torch.tensor([[START] + t[:-1]]),
        state[None],
        torch.tensor(aligned(t))[None],
    )
    a, b = zip(*assignment(t), strict=True)
    return [decode_rule(s) for s in net.rules(h[0, list(a)], h[0, list(b)]).tolist()]


def same(a, b):
    if not a or not b:
        return a == b
    return a[:2] == b[:2] and abs(a[2] - b[2]) < 1e-5


def infer(obj):
    import math

    result = []
    for c, r, _ in measured(obj):
        if c == 0:
            result.append(0)
        elif c <= 2:
            result.append(["ease", c - 1, min(0.5, math.expm1(r))])
        else:
            result.append(["gather", c - 3, max(1.1, math.exp(r))])
    return result


@torch.no_grad()
def draw(ctx, d):
    net, x, cls, vec, model = ctx
    i = d["rank"]
    img = x[i - 1 : i]
    if not d["greedy"]:
        return {"same": 0, "entries": {}, "owners": {}}
    entries = {}
    owners = {}
    for arm in ARMS:
        seq = d["greedy"][arm]["actions"]
        if arm == "program" and seq == d["greedy"]["geometry"]["actions"]:
            owners[arm] = "geometry"
            continue
        owners[arm] = arm
        codes = read_program(model, img, seq)
        if seq == d["greedy"]["program"]["actions"]:
            stored = d["greedy"]["program"]["rules"]
            if not all(same(a, b) for a, b in zip(codes, stored, strict=True)):
                raise ValueError("Program changed on replay")
            codes = stored
        base = render(net, img, {"status": "ok", "actions": seq}, i)
        equal = [0] * len(codes)
        if base["status"] == "ok":
            current = proposals(net, img, seq, vec, cls, base, equal)["free"]["drawing"]
        else:
            current = base
        z = {
            "base": base,
            "drawing": current,
            "codes": {"equal": equal, "predicted": codes},
        }
        if current["status"] == "ok":
            obj = current["geometry"]
            if obj["stitches"] != base["geometry"]["stitches"]:
                raise ValueError("Links changed")
            z["codes"]["measured"] = infer(obj)
            z["solutions"] = solve(current, z["codes"])
        entries[arm] = z
    return {
        "same": int(owners["geometry"] == owners["program"]),
        "entries": entries,
        "owners": owners,
    }


def run(
    features, data, serial, plain, relations, fit, weights, trained, decoded, out, first
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    part = "first" if first else "all"
    dm, df = inputs(decoded, part, "decode_planned_stitches")
    net, x, cfg = backbone(features, data, serial, plain, "val")
    vec, small = vectors(weights, cfg, plain, relations, fit)
    model = load(trained, plain, data, cfg, x, dm["small"])["program"]
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and not small
        and cfg["paired"] == dm["paired"]
        and dm["fit"]
        == digest(trained / ("first" if dm["small"] else "all") / "done.json")
        and (first or not dm["small"])
    ):
        raise ValueError("Study mismatch")
    ctx = net, x, heads(relations, plain, cfg), vec, model
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "predict_serial_plain",
                    "predict_pair_readout",
                    "draw_panel_vectors",
                    "train_panel_vectors",
                    "train_stitch_vertex",
                    "train_planned_stitches",
                    "predict_receiver",
                    "prepare_anonymous",
                    "free_boundary_lengths",
                    "free_pair_readout",
                    "run_free_boundary",
                    "draw_port_stream",
                )
            ),
            "weights": [
                digest(z / "done.json") for z in (plain, relations, fit, weights)
            ],
            "decoded": digest(decoded / "protocol.json"),
            "small": dm["small"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "draw_planned_stitches")[1]
    files = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        if pilot and i <= 120:
            if checked(out, pilot, i)["input"] != df[name]:
                raise ValueError("Stale pilot")
        else:
            result = draw(ctx, checked(decoded, df, i))
            record_json(
                out / name,
                json.loads(
                    compact(dict(rank=i, source=stamp, input=df[name], **result))
                ),
            )
        files[name] = digest(out / name)
        if i % 25 == 0:
            print(i, flush=True)
    finish(out, part, files)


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
        "trained",
        "decoded",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
