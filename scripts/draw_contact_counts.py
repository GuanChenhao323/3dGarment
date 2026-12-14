"""Apply image, seam-only and displaced-image guidance before loading any references."""

import argparse
import json
from pathlib import Path

import torch
from contact_guided_search import guided, pick, potentials
from direct_gather_mode import finish
from draw_count_reserve import (
    backbone,
    choose,
    generate,
    heads,
    load,
    receivers,
    restore,
    training,
    vectors,
)
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_contact_counts import predict

from sewable.gen.stitch_program import compact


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
    order,
    draw,
    guide,
    out,
    first,
):
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    recv, short = receivers(fit, cfg, plain, relations, False)
    vec, small = vectors(weights, cfg, plain, relations, fit)
    learned = load(model, cfg, plain, relations)
    nets, proof = restore(order, plain, x, cfg, False)
    tables = training(data, cfg["paired"])
    ctx = (
        net,
        heads(relations, plain, cfg),
        recv["independent"],
        vec,
        {"separate": learned["separate"]},
        tables,
    )
    probs, marginal = predict(guide, plain, data, x)
    if len(probs) != 500:
        raise ValueError("Development set only")
    prior = read(draw / "protocol.json")
    archive = read(draw / "all/done.json")
    if (
        short
        or small
        or not out.resolve().is_relative_to(Path.home().resolve())
        or prior["order"] != proof
        or prior["helpers"] != signature(prior["helpers"])
        or prior["code"] != digest(Path(__file__).with_name("draw_role_amount.py"))
        or archive["source"] != digest(draw / "protocol.json")
        or prior["paired"] != cfg["paired"]
        or prior["training"] != digest(data / "protocol.json")
        or prior["weights"]
        != [digest(f / "done.json") for f in (plain, relations, fit, weights, model)]
    ):
        raise ValueError("Wrong generator")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "baseline": digest(draw / "all/done.json"),
            "helpers": signature(
                (
                    *prior["helpers"],
                    "draw_role_amount",
                    "anonymous_pattern",
                    "contact_guided_search",
                    "train_contact_counts",
                    "draw_count_reserve",
                )
            ),
            "width": 8,
            "distribution": digest(guide / "all/done.json"),
            "shift": 194,
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    if not first:
        pilot = read(out / "first/done.json")
        for i in range(113, 121):
            checked(out, pilot["files"], i)
            name = f"case_{i:03d}.json"
            files[name] = pilot["files"][name]
    changed = 0
    for start in range(112 if first else 120, 120 if first else 500, 8):
        batch = x[start : min(start + 8, 500)]
        seq = torch.arange(start, start + len(batch))
        actual = probs[seq]
        shifted = probs[112 + (seq - 112 + 194) % 388]
        if first:
            flat = marginal.expand_as(actual)
            check = guided(nets["contact"], batch, potentials(flat, marginal))
        beams = guided(nets["contact"], batch, potentials(actual, marginal))
        controls = {
            "seams": guided(nets["contact"], batch, potentials(actual, marginal, True)),
            "shift": guided(nets["contact"], batch, potentials(shifted, marginal)),
        }
        for i, b in enumerate(beams, start + 1):
            name = f"case_{i:03d}.json"
            j = i - start - 1
            before = checked(draw, archive["files"], i)
            if first and before["beam"] != [
                {"actions": v["actions"], "logp": v["logp"]} for v in check[j]
            ]:
                raise ValueError("Neutral guidance differs from baseline")
            best = pick(b)
            same = choose(before["beam"]) == (
                None if best is None else b[best]["actions"]
            )
            if same:
                entry = before["entry"]
            else:
                entry = generate(
                    ctx, x[i - 1 : i], i, [] if best is None else [b[best]]
                )
                changed += 1
            row = {
                "rank": i,
                "source": stamp,
                "baseline": archive["files"][name],
                "beam": b,
                "pick": best,
                "entry": entry,
                "changed": int(not same),
                "controls": {k: v[j] for k, v in controls.items()},
                "p": actual[j].argmax(1).tolist(),
                "shift": shifted[j].argmax(1).tolist(),
            }
            record_json(out / name, json.loads(compact(row)))
            files[name] = digest(out / name)
        print(start + len(batch), changed, flush=True)
    if len(files) != (8 if first else 388):
        raise ValueError("Missing design")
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
        "model",
        "order",
        "draw",
        "guide",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
