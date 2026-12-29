"""Apply the three ratio predictors on identical generated addresses and directions."""

import argparse
import math
from pathlib import Path

import torch
from predict_stitch_program import digest, read

from experiments.structure import predict_program_mixture as shared
from experiments.structure import train_physical_ratios as train
from experiments.structure.corner_requests import labels

store = shared.store
model = train.model
ratio = train.ratio
STUDY = "physical_ratio_predictions"
BASE_FIT = "17eb1ddca70cf155111dcea8c481d198a0eb341fe5a326a6fe44c3e3415e065f"
ARCHIVES = {
    shared.STUDY: "4d9bb2736c6e6f4a09e7badf19c6b80828f5f27b1500f5af923770ec0bff5821",
    **shared.ARCHIVES,
}
READERS = (*ratio.ARMS, "snapped", "offset")


def restore(features, data, serial, plain, root, tower, cells, trained):
    ctx, paired = shared.restore(
        features, data, serial, plain, root, tower, cells, BASE_FIT
    )
    slots, x, _, _ = ctx
    _, _, cfg = train.reg.backbone(features, data, serial, plain, "val")
    path = root / train.STUDY / "all"
    fit = read(path / "done.json")
    if (
        digest(path / "done.json") != trained
        or read(path.parent / "protocol.json")
        != train.stamp(root, features, tower, cells, cfg)
        or fit["source"] != digest(path.parent / "protocol.json")
        or fit["orders"] != cfg["orders"]
        or fit["seams"] != 55096
        or slots.sizes != fit["sizes"]
    ):
        raise ValueError("Checkpoint source mismatch")
    ref = read(root / shared.train.STUDY / "all/done.json")
    if any(
        fit[k] != ref[k] for k in ("sizes", "state", "bands", "centers", "orders", "n")
    ):
        raise ValueError("Different structural or visual inputs")
    nets = {}
    for k in ratio.ARMS:
        net = ratio.make(slots.sizes)
        record = fit["fits"][k]
        file = path / (k + ".pt")
        if (
            digest(file) != record["hash"]
            or train.reg.parameters(net) != record["initial"]
            or len(record["loss"]) != 18
        ):
            raise ValueError("Weights")
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        nets[k] = net.eval()
    return (slots, x, nets, [1.1, *fit["centers"]]), paired


def choose(output, bin_id):
    return (
        1.1 if not bin_id else min(3.0, max(1.1, math.exp(float(output[bin_id - 1]))))
    )


def apply(ctx, i, p, codes):
    slots, x, nets, centers = ctx
    rows, stitches, _ = slots.layout(p["picks"], p["actions"])
    if stitches != p["stitches"] or len(rows) != len(codes):
        raise ValueError("Wrong generator")
    index = [j for j, c in enumerate(codes) if c and c[0] == "gather"]
    options = {k: codes.copy() for k in READERS}
    bins = {}
    if index:
        side = torch.tensor([codes[j][1] for j in index])
        original = [centers.index(codes[j][2]) for j in index]
        for k, net in nets.items():
            logp, offset = net(x[i - 1 : i], torch.zeros_like(side), rows[index], side)
            if not torch.isfinite(logp).all() or not torch.isfinite(offset).all():
                raise ValueError("Nonfinite output")
            bins[k] = logp.argmax(1).tolist()
            values = ratio.locations(offset.double())
            for j, site in enumerate(index):
                picked = bins[k][j]
                tag = codes[site][:2]
                options[k][site] = [*tag, choose(values[j], picked)]
                if k == "physical":
                    options["snapped"][site] = [*tag, centers[picked]]
                    options["offset"][site] = [*tag, choose(values[j], original[j])]
        bins["shared"] = original
    for z in options.values():
        if not labels(z).isfinite().all():
            raise ValueError("Unusable command")
        for before, after in zip(codes, z, strict=True):
            if before != after and (
                not before or before[0] != "gather" or before[:2] != after[:2]
            ):
                raise ValueError("Different role")
    return {"commands": options, "bins": bins, "positions": index}


def generate(ctx, i, items, sig):
    atoms, new, old = items
    if any(atoms["input"][k] != sig[k] for k in shared.ARCHIVES):
        raise ValueError("Unpaired program")
    return {
        "results": {
            arm: apply(ctx, i, p, atoms["predictions"][arm]["shared"])
            for arm, p in {"height": old["plans"]["height"], **new["plans"]}.items()
        }
    }


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, trained, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    ctx, paired = restore(features, data, serial, plain, root, tower, cells, trained)
    tag = {
        "archives": ARCHIVES,
        "code": digest(Path(__file__)),
        "spec": digest(train.SPEC),
        "fit": trained,
        "paired": paired,
        "modules": [
            digest(Path(m.__file__)) for m in (train, ratio, shared, model, store)
        ],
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
