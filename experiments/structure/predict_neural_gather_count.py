"""Freeze gather-count distributions on autonomous first-choice image plans."""

import argparse
import math
from pathlib import Path

import torch
from draw_signed_feed import readouts
from train_signed_feed import HIGH, LOW, K

from experiments.structure import image_closure as src

old = src.old
model = src.model
SPEC = Path("docs/neural-gather-count.md")
STUDY = "predict_neural_gather_count"
ARMS = ("original", "marginal", "mode", "expectation")


def distribution(p):
    probs = [1.0]
    for flat, a, b in p:
        if min(flat, a, b) <= 0 or not math.isclose(
            flat + a + b, 1.0, abs_tol=1e-13, rel_tol=0
        ):
            raise ValueError("Invalid probabilities")
        probs = [
            x * flat + y * (a + b)
            for x, y in zip(probs + [0.0], [0.0] + probs, strict=True)
        ]
    if not math.isclose(math.fsum(probs), 1.0, abs_tol=1e-12, rel_tol=0):
        raise ValueError("Mass drift")
    return probs


def choose(values, indices):
    return [v if i in indices else 0 for i, v in enumerate(values)]


def freeze(p, median, original):
    law = distribution(p)
    ranking = sorted(range(len(p)), key=lambda i: -max(p[i][1:]) / p[i][0])
    values = []
    for (_, a, b), m in zip(p, median, strict=True):
        side = int(b > a)
        ratio = 1 / (1 - LOW - m[side] * (HIGH - LOW) / (K - 1))
        values.append(["gather", side, min(3.0, max(1.1, ratio))])

    def top(n):
        return choose(values, set(ranking[:n]))

    if top(sum(bool(v) for v in original)) != original:
        raise ValueError("Ordering changed")
    decisions = {
        "original": original,
        "marginal": choose(values, {i for i, (f, a, b) in enumerate(p) if a + b > f}),
        "mode": top(law.index(max(law))),
        "expectation": top(math.floor(math.fsum(a + b for _, a, b in p) + 0.5)),
    }
    return {
        "p": p,
        "median": median,
        "law": law,
        "ranking": ranking,
        "values": values,
        "decisions": decisions,
    }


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
    root,
    paired,
    published,
):
    old.private(root)
    net, x, cls, _, _, models = model.context(
        features, data, serial, plain, relations, fit, prior, trained, paired
    )
    out = root / STUDY
    tag = {
        "code": old.digest(Path(__file__)),
        "spec": old.digest(SPEC),
        "archives": src.ARCHIVES,
        "paired": old.digest(paired / "paired.json"),
        "weights": [
            old.digest(p / "done.json") for p in (plain, relations, fit, prior, trained)
        ],
        "modules": [old.digest(Path(m.__file__)) for m in (old, model)],
        "helpers": model.signature(
            (
                "draw_signed_feed",
                "train_signed_feed",
                "train_stitch_vertex",
                "train_pair_readout",
                "predict_anonymous",
            )
        ),
    }
    if not published:
        out.mkdir(exist_ok=True)
        old.record_json(out / "protocol.json", tag)
    if old.read(out / "protocol.json") != tag:
        raise ValueError("Protocol drift")
    arc = [(root / k, old.bind(root / k, h)) for k, h in src.ARCHIVES.items()]
    for part, n in (("first", 8), ("all", 500)):
        rows = []
        for i in range(1, n + 1):
            sig = [idx[f"case_{i:03d}.json"] for _, idx in arc]
            plans, raw = [old.checked(p, idx, i) for p, idx in arc]
            if raw["input"] != sig[0]:
                raise ValueError("Wrong plan")
            t = plans["plans"]["joint"]["actions"]
            rules = raw["drawings"][raw["owners"]["joint"]]["entries"]["separate"][
                "rules"
            ]
            original, p, median = readouts(
                net, x[i - 1 : i], t, cls, {"separate": models["separate"]}
            )["separate"]
            if original != rules:
                raise ValueError("Prior prediction drift")
            rows.append({"rank": i, "input": sig, **freeze(p, median, original)})
            if i % 100 == 0:
                print(i, flush=True)
        model.save(out, part, rows, published)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "relations",
        "fit",
        "prior",
        "trained",
        "root",
        "paired",
    ):
        parser.add_argument(k, type=Path)
    parser.add_argument("--published", action="store_true")
    run(**vars(parser.parse_args()))
