"""Score blind plans with paired next-event heads on the actual and eight training images."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import START
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_anonymous import models_and_data, trajectory
from predict_stitch_program import digest, record_json
from propose_bundle_graphs import BLIND, FIT, WIDTH
from seam_fragments import signature
from torch.nn import functional as F
from train_pair_readout import backbone

from sewable.gen.stitch_program import ARMS

SEED = 1215
CONTROL = 8


def loglikes(net, images, actions, verify):
    steps = trajectory(actions)[None]
    token = steps[:, :, :1].squeeze(-1)
    prior = F.pad(token[:, :-1], (1, 0), value=START)
    n = len(images)
    latent = net.image(images)
    left, _ = net.forward_plan(
        net.features(latent, prior.expand(n, -1), steps[:, :, 1:4].expand(n, -1, -1))
    )
    logits = net.next_event(left)
    if verify:
        ref = net(images[:1], steps, torch.tensor([len(actions)]))[0]
        torch.testing.assert_close(logits[:1], ref, atol=2e-5, rtol=1e-5)
    values = (
        logits.double()
        .log_softmax(-1)
        .gather(-1, token.expand(n, -1).unsqueeze(-1))
        .squeeze(-1)
        .sum(1)
    )
    if not torch.isfinite(values).all():
        raise ValueError("Nonfinite log-likelihood")
    return values


def delta(values):
    x = values[0].item()
    y = torch.logsumexp(values[1:], 0).item() - math.log(len(values) - 1)
    return {"sum": x, "contrast": x - y}


def rank(models, images, plans, verify):
    cache = {}
    results = {}
    for mode, group in plans.items():
        seq = group["candidates"]
        if not 1 <= len(seq) <= WIDTH:
            raise ValueError("Wrong proposal count")
        for r in seq:
            key = tuple(r["actions"])
            if key not in cache:
                cache[key] = {
                    a: delta(loglikes(models[a], images, r["actions"], verify))
                    for a in ARMS
                }
        scores = [cache[tuple(r["actions"])] for r in seq]
        picks = {"mass": group["choice"]}
        if picks["mass"] != min(
            range(len(seq)), key=lambda j: (seq[j]["broad"], seq[j]["fine"], j)
        ):
            raise ValueError("Changed selector")
        for arm in ARMS:
            for k in ("sum", "contrast"):
                combined = [
                    r["fine"] - s[arm][k] for r, s in zip(seq, scores, strict=True)
                ]
                picks[arm + "_" + k] = min(
                    range(len(seq)), key=lambda j: (combined[j], j)
                )
        results[mode] = {"scores": scores, "picks": picks}
    return results


@torch.no_grad()
def run(features, data, serial, plain, root, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    part = "first" if first else "all"
    m, files = inputs(root / "blind", part, "propose_bundle_graphs")
    if (
        m["baseline"] != BLIND
        or m["fit"] != FIT
        or m["width"] != WIDTH
        or not root.resolve().is_relative_to((Path.home() / "sim_outputs").resolve())
    ):
        raise ValueError("Wrong study")
    nets, x, proof = models_and_data(features, data, serial)
    _, train, cfg = backbone(features, data, serial, plain, "train")
    _, v, cfg2 = backbone(features, data, serial, plain, "val")
    if (
        cfg != cfg2
        or cfg["paired"] != m["paired"]
        or len(train) != 10000
        or len(x) != 500
        or not torch.equal(x, v)
    ):
        raise ValueError("Unmatched training or validation inputs")
    idx = (
        np.random.default_rng(SEED)
        .choice(len(train), size=CONTROL, replace=False)
        .tolist()
    )
    controls = train[idx]
    out = root / "rank"
    out.mkdir(exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "proposals": digest(root / "blind/protocol.json"),
            "controls": idx,
            "weights": proof,
            "normalizer": digest(plain / "done.json"),
            "helpers": signature(
                (
                    "propose_bundle_graphs",
                    "predict_anonymous",
                    "anonymous_model",
                    "anonymous_pattern",
                    "train_pair_readout",
                    "mate_image_features",
                )
            ),
        },
    )
    h = digest(out / "protocol.json")
    old = None if first else inputs(out, "first", "rank_bundle_graphs")[1]
    saved = {}
    for i in range(113, 121 if first else 501):
        name = f"case_{i:03d}.json"
        d = checked(root / "blind", files, i)
        if old and i <= 120:
            obj = checked(out, old, i)
        else:
            images = torch.cat([x[i - 1 : i], controls])
            obj = {
                "rank": i,
                "source": h,
                "input": files[name],
                "choices": rank(nets, images, d["plans"], first),
            }
            record_json(out / name, obj)
        if obj["input"] != files[name]:
            raise ValueError("Changed input")
        saved[name] = digest(out / name)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, part, saved)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
