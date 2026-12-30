"""Lock gather ratios on generated addresses without opening any reference grades."""

import argparse
from pathlib import Path

import predict_bundle_axis as axis
import torch
from predict_stitch_program import digest, read

from experiments.structure import draw_boundary_geometry as bridge
from experiments.structure import train_shared_intervals as fit

source = fit.source
store = bridge.store
STUDY = "shared_interval_draw"
ARCHIVES = {k: bridge.ARCHIVES[k] for k in ("height_draw", "count_transfer")}
ARMS = ("median", "prior", "zero", "shift", "visual")


def load(root, receipt):
    path = root / fit.STUDY
    cfg = fit.stamp(root)
    checkpoint = path / "all/done.json"
    if digest(checkpoint) != receipt or read(path / "protocol.json") != cfg:
        raise ValueError("Different model")
    meta = read(checkpoint)
    if meta["protocol"] != digest(path / "protocol.json") or meta["n"] != 10000:
        raise ValueError("Missing full fit")
    nets = {}
    for k in fit.ARMS:
        m = fit.model(meta["groups"])
        info = meta["fits"][k]
        file = path / "all" / (k + ".pt")
        if digest(file) != info["file"] or source.reg.parameters(m) != info["initial"]:
            raise ValueError("Changed weights")
        m.load_state_dict(torch.load(file, weights_only=True, map_location="cpu"))
        if source.reg.parameters(m) != info["trained"]:
            raise ValueError("Failed to restore")
        nets[k] = m.eval()
    return nets


def generate(i, items, sig, nets, x, bank, groups, keys, prior):
    base, extra = items
    if extra["input"]["height_draw"] != sig["height_draw"]:
        raise ValueError("Different plan")
    median = extra["rules"]["aligned"]
    plan = {**base["plans"]["height"], "operations": median}
    slots = axis.addresses(plan, bank)
    selected = {}
    for t, ((h, j, s), op) in enumerate(zip(slots, median, strict=True)):
        types, logs, _ = bank["bank"][h][j]
        c = types[s]
        if axis.code(c, logs[s]) != op:
            raise ValueError("Original command mismatch")
        if c in (5, 6):
            role = source.vote.donor(c, bank["flat_vocab"][h][s][2])
            name = f"{h}_{j}_{role}"
            if op[:2] != ["gather", c - 5] or name not in groups:
                raise ValueError("Direction drift")
            selected[t] = name
    labels = sorted(set(selected.values()))
    codes = {k: median.copy() for k in ARMS}
    if labels:
        design = x[[i - 1, (i - 1 + 250) % 500]]
        js = torch.tensor([keys[k] for k in labels])
        for k in ARMS[1:]:
            if k == "prior":
                amounts = {g: prior[g] for g in labels}
            else:
                net = nets["zero" if k == "zero" else "visual"]
                feats = torch.zeros_like(design) if k == "zero" else design
                idx = torch.full((len(js),), int(k == "shift"), dtype=torch.long)
                logits = net(feats, idx, js)
                if not torch.isfinite(logits).all():
                    raise ValueError("Nonfinite")
                amounts = dict(
                    zip(
                        labels, fit.GRID[logits.argmax(1).numpy()].tolist(), strict=True
                    )
                )
            for t, name in selected.items():
                ratio = amounts[name]
                if ratio is None or not 1.1 <= ratio <= 3:
                    raise ValueError("Missing group estimate")
                codes[k][t] = [*median[t][:2], ratio]
    return {"codes": codes, "variable": sorted(selected), "groups": labels}


@torch.no_grad()
def run(
    features, data, serial, plain, paired, root, tower, cells, receipt, full, published
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    nets = load(root, receipt)
    _, _, cfg = source.reg.backbone(features, data, serial, plain, "val")
    d = root / "regional_fit/all"
    if (
        read(root / source.STUDY / "protocol.json")
        != source.stamp(features, data, paired, root, tower, cells, cfg)
        or digest(d / "done.json") != source.pred.dec.FIT
        or any(
            read(root / k / "protocol.json")["paired"] != cfg["paired"]
            for k in ARCHIVES
        )
    ):
        raise ValueError("Changed inputs")
    m = read(d / "done.json")
    m["flat_vocab"] = [q for block in m["vocab"] for q in block]
    test, _ = source.reg.visual(features, tower, cells, "val", 500, source.state(d, m))
    x = test[:, -source.reg.D :].float()
    groups = read(root / source.STUDY / "all/votes.json")
    keys = {k: j for j, k in enumerate(sorted(groups))}
    prior = {
        k: source.vote.mode(v["intervals"], v["center"])[0] for k, v in groups.items()
    }
    tag = {
        "archives": ARCHIVES,
        "fit": receipt,
        "code": digest(Path(__file__)),
        "spec": digest(fit.SPEC),
        "paired": cfg["paired"],
        "helpers": [
            digest(Path(q.__file__)) for q in (fit, source, source.vote, axis, store)
        ],
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(i, items, sig, nets, x, m, groups, keys, prior),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "features",
        "data",
        "serial",
        "plain",
        "paired",
        "root",
        "tower",
        "cells",
    ):
        p.add_argument(key, type=Path)
    p.add_argument("receipt")
    for key in ("full", "published"):
        p.add_argument("--" + key, action="store_true")
    run(**vars(p.parse_args()))
