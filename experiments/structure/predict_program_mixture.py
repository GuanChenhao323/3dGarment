"""Read all commands before drawing or opening development references."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import draw_supervision as store
from experiments.structure import train_program_mixture as train
from experiments.structure.corner_requests import labels

model = train.model
reg = train.reg
STUDY = "shared_program_predictions"
ARCHIVES = {
    "panel_tuple_plans": "c9a68c015e5c4d323ffdebe0c547d9bdbb7551a6f53e8237f286046a5240fadb",
    "height_draw": "e4a19b6a382c77c54efde20bc9661718a384cc99b84e62bc4d29fe5a11145fab",
}


def restore(features, data, serial, plain, root, tower, cells, trained):
    _, _, cfg = reg.backbone(features, data, serial, plain, "val")
    bank = root / "regional_fit/all"
    path = root / train.STUDY / "all"
    stamp = train.stamp(root, features, tower, cells, cfg)
    fit = read(path / "done.json")
    if (
        digest(path / "done.json") != trained
        or read(path.parent / "protocol.json") != stamp
        or fit["source"] != digest(path.parent / "protocol.json")
        or fit["n"] != 10000
        or fit["orders"] != cfg["orders"]
        or digest(bank / "done.json") != train.height.FIT
    ):
        raise ValueError("Mismatch in visual conditioning")
    info = read(bank / "done.json")
    state = {}
    for k in ("mean", "std"):
        file = bank / (k + ".npy")
        if digest(file) != fit["state"][k]:
            raise ValueError("Training features")
        state[k] = np.load(file, allow_pickle=False)
    x, _ = reg.visual(features, tower, cells, "val", 500, state)
    keys = list(map(tuple, info["keys"]))
    slots = model.Slots(keys, info["vocab"], fit["bands"])
    if slots.sizes != fit["sizes"]:
        raise ValueError("Changed option dictionary")
    nets = {}
    for k in train.ARMS:
        net = train.make(slots.sizes)
        src = path / (k + ".pt")
        check = fit["fits"][k]
        if (
            reg.parameters(net) != check["initial"]
            or digest(src) != check["hash"]
            or len(check["loss"]) != 18
        ):
            raise ValueError("Wrong checkpoint")
        net.load_state_dict(torch.load(src, map_location="cpu", weights_only=True))
        nets[k] = net.eval()
    return (slots, x, nets, model.commands(fit["centers"])), cfg["paired"]


def generate(ctx, i, items, sig):
    ps, previous = items
    if ps["input"]["height_draw"] != sig["height_draw"]:
        raise ValueError("Unpaired baseline")
    slots, x, nets, lut = ctx
    outputs = {}
    for arm, p in {"height": previous["plans"]["height"], **ps["plans"]}.items():
        rows, stitches, _ = slots.layout(p["picks"], p["actions"])
        if stitches != p["stitches"]:
            raise ValueError("Order drift")
        ids, cols = model.pack([rows])
        out = {}
        for k, net in nets.items():
            gate, parts = net(x[i - 1 : i], ids, cols)
            choices, winner, scores = model.decode(gate[0], model.distribution(parts))
            if k == "independent":
                out[k] = [lut[t] for t in choices[0]]
            else:
                moves = [[lut[t] for t in path] for path in choices]
                out.update(
                    marginal=moves[0],
                    shared=moves[winner],
                    components=moves[1:],
                    chosen=winner,
                    log_mass=scores,
                    log_weights=gate[0].tolist(),
                )
        for codes in [out["independent"], out["marginal"], *out["components"]]:
            if len(codes) != len(stitches) or not labels(codes).isfinite().all():
                raise ValueError("Invalid commands")
        outputs[arm] = out
    return {"predictions": outputs}


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, trained, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ctx, paired = restore(features, data, serial, plain, root, tower, cells, trained)
    tag = {
        "code": digest(Path(__file__)),
        "paired": paired,
        "spec": digest(train.SPEC),
        "archives": ARCHIVES,
        "fit": trained,
        "modules": [digest(Path(m.__file__)) for m in (model, train, store, reg)],
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(ctx, i, items, sig),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in train.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("trained")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
