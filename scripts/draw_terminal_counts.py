"""Apply the terminal contact prior to the frozen original search, without any reference input."""

import argparse
import json
from pathlib import Path

import torch
from contact_guided_search import pick, potentials
from direct_gather_mode import finish
from draw_count_reserve import (
    backbone,
    choose,
    generate,
    heads,
    load,
    receivers,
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
    guided_draw,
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
    from compare_vertex_transfer import inputs
    from separate_count_guidance import rerank

    meta, weights_files = inputs(guided_draw, "all", "draw_contact_counts")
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
        or meta["baseline"] != digest(draw / "all/done.json")
        or meta["distribution"] != digest(guide / "all/done.json")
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
                    "draw_contact_counts",
                    "separate_count_guidance",
                    "compare_vertex_transfer",
                )
            ),
            "width": 8,
            "distribution": digest(guide / "all/done.json"),
            "draw": digest(guided_draw / "all/done.json"),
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
    exact = potentials(probs, marginal)[1]
    redrawn = 0
    for i in range(113 if first else 121, 121 if first else 501):
        name = f"case_{i:03d}.json"
        before = checked(draw, archive["files"], i)
        prev = checked(guided_draw, weights_files, i)
        if prev["baseline"] != archive["files"][name]:
            raise ValueError("Changed source")
        b = rerank(before["beam"], exact[i - 1], False)
        best = pick(b)
        original = choose(before["beam"])
        guided_actions = (
            None if prev["pick"] is None else prev["beam"][prev["pick"]]["actions"]
        )
        new = None if best is None else b[best]["actions"]
        if new == original:
            owner = "original"
        elif new == guided_actions:
            owner = "guided"
        else:
            owner = "terminal"
        row = {
            "rank": i,
            "source": stamp,
            "baseline": archive["files"][name],
            "beam": b,
            "pick": best,
            "owner": owner,
            "changed": int(original != new),
        }
        if owner == "terminal" or first:
            entry = generate(ctx, x[i - 1 : i], i, [] if best is None else [b[best]])
            if owner == "terminal":
                row["entry"] = entry
                redrawn += 1
            elif compact(entry) != compact(
                (before if owner == "original" else prev)["entry"]
            ):
                raise ValueError("Reused drawing drift")
        changed += row["changed"]
        record_json(out / name, json.loads(compact(row)))
        files[name] = digest(out / name)
    print("changed", changed, "redrawn", redrawn, flush=True)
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
        "guided_draw",
        "draw",
        "guide",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
