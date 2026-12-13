"""Predict from the class-count control on the same generated sequences without references."""

import argparse
import json
from pathlib import Path

import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_interval_program import readouts
from draw_live_address import selected
from draw_port_stream import checked
from predict_pair_readout import heads
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_prevalence_control import load, sources

from sewable.gen.stitch_program import compact


@torch.no_grad()
def run(features, data, serial, plain, relations, trained, pred, draw, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    cls = heads(relations, plain, cfg)
    model = load(trained, cfg, plain, relations)
    _, a = inputs(pred, "all", "predict_completed_pairs")
    meta, b = inputs(draw, "all", "draw_interval_program")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["inputs"][0] != digest(pred / "all/done.json")
        or cfg["paired"] != meta["paired"]
        or len(x) != 500
    ):
        raise ValueError("Changed split")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "fit": digest(trained / "done.json"),
            "paired": cfg["paired"],
            "draw": digest(draw / "all/done.json"),
            "helpers": {
                **meta["helpers"],
                **sources(),
                **signature(("train_prevalence_control", "draw_interval_program")),
            },
        },
    )
    pilot = {} if first else inputs(out, "first", "read_prevalence_control")[1]
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        src = checked(pred, a, i)
        prior = checked(draw, b, i)
        if prior["input"][0] != a[f]:
            raise ValueError("Changed path")
        rules, prob = [], []
        if prior["entries"]:
            tokens = selected(src["plain"])
            rules, prob = readouts(net, x[i - 1 : i], tokens, cls, {"count": model})[
                "count"
            ]
            if len(rules) != len(prior["entries"]["interval"]["rules"]):
                raise ValueError("Different address count")
        row = {"rank": i, "source": stamp, "input": b[f], "rules": rules, "prob": prob}
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        if not first and i <= 8 and files[f] != pilot[f]:
            raise ValueError("Pilot changed")
        if i % 100 == 0:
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
        "trained",
        "pred",
        "draw",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
