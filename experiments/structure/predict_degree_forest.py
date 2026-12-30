"""Seal autonomous forest predictions before reading design references."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import degree_transport as transport
from experiments.structure import predict_boundary_energy as original
from experiments.structure import train_degree_forest as fit

dec, store, check = original.dec, original.store, fit.check
CONTROL = "5d878c101f8c7cab746a31102ed467d59144d8a4bcd55612f57e21e3586ad776"
STUDY = "degree_forest_plans"
ARMS = ("mean", "shift", "aligned")


def prepare(features, data, serial, plain, root, tower, cells, trained):
    src = root / fit.STUDY
    cfg = read(src / "protocol.json")
    rec = read(src / "all/done.json")
    _, _, info = dec.backbone(features, data, serial, plain, "val")
    check(
        cfg == fit.stamp(root, features, tower, cells, info)
        and rec["source"] == digest(src / "protocol.json")
        and trained == digest(src / "all/done.json")
        and rec["hash"] == digest(src / "all/head.pt")
        and rec["n"] == 10000
        and rec["orders"] == info["orders"]
    )
    m, old, h = original.load_bank(
        root, features, data, serial, plain, tower, cells, cfg["joint"]
    )
    check(h == cfg["paired"])
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in a]
        for k, a in zip(keys, m["vocab"], strict=True)
    ]
    s = dec.Search(keys, vocab)
    f = transport.Forest(s, rec["graph"])
    raw, logits = old["joint"]
    logits = logits.astype(np.float64)
    marg = f.marginals(logits)
    net = fit.network(rec["dim"], f.widths)
    net.load_state_dict(
        torch.load(src / "all/head.pt", map_location="cpu", weights_only=True)
    )
    check(fit.reg.parameters(net) == rec["weights"])
    state = {
        k: np.load(root / "regional_fit/all" / (k + ".npy"), allow_pickle=False)
        for k in ("mean", "std")
    }
    x, _ = fit.reg.visual(features, tower, cells, "val", 500, state)
    kernel = np.concatenate(list(fit.kernels(net, x, f.widths)))
    mean = np.broadcast_to(np.array(rec["mean"]), kernel.shape)
    scaled = {}
    stats = {}
    for name, k in zip(ARMS, (mean, np.roll(kernel, 250, axis=0), kernel), strict=True):
        scaled[name], stats[name] = f.scale(k, marg)
    tag = {
        "code": digest(Path(__file__)),
        "fit": trained,
        "spec": digest(fit.SPEC),
        "paired": h,
        "archives": {original.STUDY: CONTROL},
        "modules": [
            digest(Path(v.__file__)) for v in (fit, transport, original, store, dec)
        ],
        "scaling": stats,
        "tables": {
            k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in scaled.items()
        },
    }
    print("Scaling", stats, flush=True)
    return tag, f, m["bank"], raw, logits, marg, scaled


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, trained, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    tag, f, bank, raw, logits, _, scaled = prepare(
        features, data, serial, plain, root, tower, cells, trained
    )
    s = f.search

    def generate(i, items, sig):
        j = i - 1
        base = items[0]["plans"]["joint"]
        dec.check(s, bank, base, raw[j], logits[j])
        ids = s.offsets[:-1] + base["picks"]
        plans = {}
        for k, lift in scaled.items():
            v = f.solve(logits[j], lift[j], ids)
            v = dec.attach(s, v, bank, raw[j])
            dec.check(s, bank, v, raw[j], logits[j])
            if "actions" in v:
                selected = s.offsets[:-1] + v["picks"]
                diff = (
                    base["regret"]
                    - v["regret"]
                    + v["paired"]
                    - lift[j, f.selected(ids)].sum()
                )
                check(
                    v["regret"] >= base["regret"] - 1e-5
                    and abs(v["gain"] - diff) < 1e-5
                )
                if np.array_equal(ids, selected):
                    check(v["operations"] == base["operations"])
            plans[k] = v
        return {"plans": plans}

    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.original.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("trained")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
