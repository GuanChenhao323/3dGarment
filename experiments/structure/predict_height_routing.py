"""Blind generation and a local-window intervention for the placement study."""

import argparse
from pathlib import Path

import decode_regional_programs as dec
import numpy as np
import torch
from predict_stitch_program import digest, read, record_json

from experiments.structure import draw_novel_counts as archive
from experiments.structure import train_height_routing as fit

old = archive.old
STUDY = "height_draw"
ARMS = (*fit.ARMS, "shift")
CONTROL = "ccbc6fa2344038fe8ffad68eb3d83c58281c26be47cdc4a4114f403679b3b82e"


def logits(net, x, shift):
    if len(x) % 2:
        raise ValueError("Unpaired intervention")
    local = x.roll(len(x) // 2, 0) if shift else x
    return torch.cat(
        [net.net(a, b) for a, b in zip(x.split(112), local.split(112), strict=True)]
    )


def load_bank(root, features, data, serial, plain, tower, cells, trained):
    path = root / fit.STUDY / "all"
    _, _, cfg = dec.backbone(features, data, serial, plain, "val")
    info = fit.stamp(root, features, tower, cells, cfg)
    record = read(path / "done.json")
    baseline = root / "regional_fit/all"
    m = read(baseline / "done.json")
    if (
        digest(path / "done.json") != trained
        or read(path.parent / "protocol.json") != info
        or record["source"] != digest(path.parent / "protocol.json")
        or record["n"] != 10000
        or record["orders"] != cfg["orders"]
        or m["state"] != record["state"]
        or len(m["width"]) != len(record["bands"])
        or set(record["fits"]) != set(fit.ARMS)
        or any(
            digest(baseline / (k + ".npy")) != m["state"][k] for k in ("mean", "std")
        )
    ):
        raise ValueError("Changed model")
    state = {
        k: np.load(baseline / (k + ".npy"), allow_pickle=False) for k in ("mean", "std")
    }
    x, _ = fit.reg.visual(features, tower, cells, "val", 500, state)
    parent = torch.tensor(m["parent"])
    scores = {}
    for k in fit.ARMS:
        torch.manual_seed(dec.SEED)
        net = dec.restore(fit.network(m["width"], record["bands"], k), path, k)
        for key in (k, "shift") if k == "height" else (k,):
            z = logits(net, x, key == "shift")
            if not torch.isfinite(z).all():
                raise ValueError("Nonfinite logits")
            scores[key] = z.numpy(), dec.pool(z, parent, len(m["bank"])).numpy()
    return m, scores, cfg["paired"]


def predict(idx, scores, decoder, search, bank):
    result = {}
    for arm, (raw, merged) in scores.items():
        v = dec.attach(decoder, decoder.decode(merged[idx])["joint"], bank, raw[idx])
        dec.check(search, bank, v, raw[idx], merged[idx])
        result[arm] = v
    return result


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, trained, full, published):
    old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, scores, paired = load_bank(
        root, features, data, serial, plain, tower, cells, trained
    )
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    decoder = dec.Decoder(keys, vocab)
    search = dec.Search(keys, vocab)
    index = old.bind(root / "regional_draw", CONTROL)
    tag = {
        "code": digest(Path(__file__)),
        "fit": trained,
        "control": CONTROL,
        "spec": digest(fit.SPEC),
        "paired": paired,
        "sources": [digest(Path(mod.__file__)) for mod in (archive, old, fit, dec)],
        "helpers": dec.signature(
            (
                "plan_typed_links",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "train_typed_links",
                "read_bundle_roles",
            )
        ),
    }
    out = root / STUDY
    if not published:
        out.mkdir(exist_ok=True)
        record_json(out / "protocol.json", tag)
    if read(out / "protocol.json") != tag:
        raise ValueError("Drift")
    if full:
        old.base.check(out, "first")
    rows = []
    for i in range(1, 501 if full else 9):
        plans = predict(i - 1, scores, decoder, search, m["bank"])
        rows.append({"rank": i, "input": index[f"case_{i:03d}.json"], "plans": plans})
        if i % 25 == 0:
            print(i, flush=True)
        if i == 8:
            archive.save(out, "first", rows, published)
    if full:
        archive.save(out, "all", rows, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("trained")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
