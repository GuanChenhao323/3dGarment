"""Generate autonomous layouts and attach the same readers to frozen Height plans."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import draw_supervision as store
from experiments.structure import predict_height_routing as base
from experiments.structure import train_branch_supervision as train
from experiments.structure.predict_composition import HEIGHT

old, dec = base.old, base.dec
STUDY = "branch_supervision_draw"


def generate(i, items, scores, decoder, search, bank):
    baseline = items[0]["plans"]["height"]
    plans = {}
    fixed = {}
    for arm, (raw, merged) in scores.items():
        choice = decoder.decode(merged[i])["joint"]
        v = dec.attach(decoder, choice, bank, raw[i])
        dec.check(search, bank, v, raw[i], merged[i])
        plans[arm] = v
        fixed[arm] = (
            dec.on_plan(decoder, baseline, bank, raw[i])
            if "actions" in baseline
            else []
        )
    return {"plans": plans, "fixed": fixed}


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
        width = m["width"]
        net = dec.restore(train.make(width, record["bands"]), path, arm)
        raw = base.logits(net, x, False)
        z = dec.pool(raw, parent, len(m["bank"]))
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite structural scores")
        scores[arm] = (raw.numpy(), z.numpy())
    if read(root / base.STUDY / "protocol.json")["paired"] != info["paired"]:
        raise ValueError("Unaligned image inputs")
    tag = {
        "archives": {base.STUDY: HEIGHT},
        "code": digest(Path(__file__)),
        "fit": trained,
        "paired": info["paired"],
        "spec": digest(train.SPEC),
        "sources": [digest(Path(s.__file__)) for s in (train, base, old, dec, store)],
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
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(
            i - 1, items, scores, decoder, search, m["bank"]
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in base.fit.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("trained")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
