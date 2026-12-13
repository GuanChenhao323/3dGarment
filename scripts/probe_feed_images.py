"""Blind conditional gather probabilities under image substitution on identical generated paths."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_port_stream import checked
from draw_signed_feed import readouts
from predict_pair_readout import heads
from predict_stitch_program import digest, record_json
from seam_fragments import signature
from train_pair_readout import backbone
from train_signed_feed import load

from sewable.gen.stitch_program import compact

MODES = ("image", "mixture", "sharp", "contrast")


def distributions(logp, background):
    mix = torch.logsumexp(background, 0) - np.log(len(background))
    if mix.shape != logp.shape:
        raise ValueError("Different addresses")
    return {
        k: z.log_softmax(-1)
        for k, z in zip(
            MODES, (logp, mix, 1.5 * logp, 1.5 * logp - 0.5 * mix), strict=True
        )
    }


def predict(net, cls, head, img, training, tokens, prior):
    values = []

    def capture(module, inputs, output):
        values.append(output[1].double().log_softmax(-1))

    handle = head.register_forward_hook(capture)
    try:
        for j, x in enumerate([img, *training.split(1)]):
            v = readouts(net, x, tokens, cls, {"separate": head})["separate"]
            if not j and json.loads(compact(v)) != prior:
                raise ValueError("Changed baseline predictions")
    finally:
        handle.remove()
    if len(values) != 9 or not torch.stack(values).isfinite().all():
        raise ValueError("Invalid amounts")
    laws = distributions(values[0], torch.stack(values[1:]))
    return {m: v.tolist() for m, v in laws.items()}


@torch.no_grad()
def run(features, data, serial, plain, relations, trained, pred, draw, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    _, train, cfg2 = backbone(features, data, serial, plain, "train")
    ids = np.random.default_rng(1212).choice(10000, 8, replace=False).tolist()
    cls = heads(relations, plain, cfg)
    head = load(trained, cfg, plain, relations)["separate"]
    pm, pf = inputs(pred, "all", "predict_completed_pairs")
    dm, df = inputs(draw, "all", "draw_signed_feed")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg2 != cfg
        or len(x) != 500
        or len(train) != 10000
        or dm["trained"] != digest(trained / "done.json")
        or pm["paired"] != cfg["paired"]
        or dm["pred"] != digest(pred / "all/done.json")
    ):
        raise ValueError("Wrong archives")
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **dm["helpers"],
                **signature(
                    (
                        "draw_signed_feed",
                        "predict_completed_pairs",
                        "train_signed_feed",
                        "train_pair_readout",
                    )
                ),
            },
            "draw": digest(draw / "all/done.json"),
            "trained": dm["trained"],
            "images": ids,
            "paired": cfg["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        p = checked(pred, pf, i)
        d = checked(draw, df, i)
        f = out / f"case_{i:03d}.json"
        if d["input"] != pf[f.name]:
            raise ValueError("Unpaired path")
        b = d["paths"]["plain"]
        entry = b["entries"][b["owners"]["separate"]]
        valid = entry["drawing"]["status"] == "ok"
        probabilities = (
            predict(
                net,
                cls,
                head,
                x[i - 1 : i],
                train[ids],
                selected(p["plain"]),
                b["pred"]["separate"],
            )
            if valid and entry["rules"]
            else {}
        )
        record_json(
            f,
            {
                "rank": i,
                "source": stamp,
                "input": df[f.name],
                "probabilities": probabilities,
            },
        )
        files[f.name] = digest(f)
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
