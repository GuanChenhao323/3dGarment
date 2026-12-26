"""Decode independent training controls, retrieving commands after structural choice."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read, record_json

from experiments.structure import predict_height_routing as base
from experiments.structure import train_height_controls as train

old = base.old
dec = base.dec
STUDY = "supervision_draw"
HEIGHT = "e4a19b6a382c77c54efde20bc9661718a384cc99b84e62bc4d29fe5a11145fab"


def structural(arm, z, parent, n):
    if arm == "direct":
        if z.shape[1] != n:
            raise ValueError("Not a structural output")
        return z
    if arm not in ("shuffled", "marginal") or z.shape[1] != len(parent):
        raise ValueError("Unexpected expanded output")
    return dec.pool(z, parent, n)


def training_counts(bank):
    return np.asarray(
        [v[2] for options in bank for v in (options or [(None, None, 0)])],
        dtype=np.float32,
    )


def predict(i, scores, decoder, search, bank, counts):
    results = {}
    for arm, (raw, merged) in scores.items():
        choice = decoder.decode(merged[i])["joint"]
        lookup = arm != "shuffled"
        reader = counts if lookup else raw[i]
        out = dec.attach(decoder, choice, bank, reader)
        dec.check(search, bank, out, reader, merged[i])
        if lookup and "actions" in out and out["operations"] != out["mode"]:
            raise ValueError("A structural policy emitted a nonmodal instruction")
        results[arm] = {**out, "reader": "mode" if lookup else "shuffled"}
    return results


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, trained, full, published):
    old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path = root / train.STUDY / "all"
    _, _, cfg = dec.backbone(features, data, serial, plain, "val")
    info = train.stamp(root, features, tower, cells, cfg)
    record = read(path / "done.json")
    ref = read(root / base.fit.STUDY / "all/done.json")
    baseline = root / "regional_fit/all"
    m = read(baseline / "done.json")
    if (
        digest(path / "done.json") != trained
        or info != read(path.parent / "protocol.json")
        or record["source"] != digest(path.parent / "protocol.json")
        or record["n"] != 10000
        or record["orders"] != cfg["orders"]
        or record["bands"] != ref["bands"]
        or record["direct"] != list(map(len, m["vocab"]))
        or set(record["fits"]) != set(train.ARMS)
        or any(
            digest(baseline / (k + ".npy")) != m["state"][k] for k in ("mean", "std")
        )
    ):
        raise ValueError("Changed inputs")
    state = {
        k: np.load(baseline / (k + ".npy"), allow_pickle=False) for k in ("mean", "std")
    }
    x, _ = train.reg.visual(features, tower, cells, "val", 500, state)
    parent = torch.tensor(m["parent"])
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    decoder = dec.Decoder(keys, vocab)
    search = dec.Search(keys, vocab)
    scores = {}
    for arm in train.ARMS:
        width = record["direct"] if arm == "direct" else m["width"]
        net = dec.restore(train.make(width, record["bands"]), path, arm)
        raw = base.logits(net, x, False)
        z = structural(arm, raw, parent, len(m["bank"]))
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite structural scores")
        scores[arm] = (raw.numpy() if arm == "shuffled" else None, z.numpy())
    counts = training_counts(m["bank"])
    index = old.bind(root / base.STUDY, HEIGHT)
    if read(root / base.STUDY / "protocol.json")["paired"] != info["paired"]:
        raise ValueError("Unaligned image inputs")
    tag = {
        "code": digest(Path(__file__)),
        "fit": trained,
        "height": HEIGHT,
        "paired": info["paired"],
        "spec": digest(train.SPEC),
        "sources": [
            digest(Path(s.__file__)) for s in (train, base, old, dec, base.archive)
        ],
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
        raise ValueError("Protocol drift")
    if full:
        old.base.check(out, "first")
    rows = []
    for i in range(1, 501 if full else 9):
        plans = predict(i - 1, scores, decoder, search, m["bank"], counts)
        rows.append({"rank": i, "input": index[f"case_{i:03d}.json"], "plans": plans})
        if i <= 8 or i % 25 == 0:
            print(i, flush=True)
        if i == 8:
            base.archive.save(out, "first", rows, published)
    if full:
        base.archive.save(out, "all", rows, published)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in base.fit.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("trained")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
