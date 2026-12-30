"""Choose a single action on frozen, independently generated groups before grading."""

import argparse
from pathlib import Path

import torch
from predict_stitch_program import digest, read

from experiments.structure import train_design_actions as fit

source = fit.source
old = fit.old
store = old.store
STUDY = "design_action_draw"
ARCHIVES = {
    old.STUDY: "2792de1690237e932a24cbaae290f3c56e2cb84712ca4c6defeda2356969cbcd"
}
ARMS = ("median", "forced", "zero", "shift", "visual", "independent")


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


def select(logits, force=False):
    if logits.shape != (1 + len(fit.GRID),) or not torch.isfinite(logits).all():
        raise ValueError("Invalid logits")
    return 1 + int(logits[1:].argmax()) if force else int(logits.argmax())


def generate(i, prev, nets, x, keys):
    median = prev["codes"]["median"]
    labels = prev["groups"]
    variable = prev["variable"]
    if bool(labels) != bool(variable) or len(set(labels)) != len(labels):
        raise ValueError("Invalid generated groups")
    codes = {k: median.copy() for k in ARMS}
    codes["independent"] = prev["codes"]["visual"]
    choices = {}
    if labels:
        lay = torch.zeros(1, len(keys))
        lay[0, [keys[k] for k in labels]] = 1
        current = x[[i - 1]]
        aligned = nets["visual"](current, lay)[0]
        for k, logits in (
            ("visual", aligned),
            ("forced", aligned),
            ("zero", nets["zero"](torch.zeros_like(current), lay)[0]),
            ("shift", nets["visual"](x[[(i - 1 + 250) % 500]], lay)[0]),
        ):
            a = select(logits, k == "forced")
            choices[k] = a
            if a:
                for j in variable:
                    codes[k][j] = [*median[j][:2], float(fit.GRID[a - 1])]
    return {"codes": codes, "choices": choices, "groups": labels, "variable": variable}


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
    tag = {
        "archives": ARCHIVES,
        "fit": receipt,
        "code": digest(Path(__file__)),
        "spec": digest(fit.SPEC),
        "paired": cfg["paired"],
        "helpers": [
            digest(Path(q.__file__)) for q in (fit, source, source.vote, old, store)
        ],
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(i, items[0], nets, x, keys),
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
