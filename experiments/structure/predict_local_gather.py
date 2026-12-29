"""Predict gather amounts from frozen training intervals before reference scoring."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import fit_local_gather as fit
from experiments.structure import predict_branch_axis as base

pred = fit.pred
STUDY = "ordered_gather_draw"
ARCHIVES = {
    pred.STUDY: base.ARCHIVES[pred.STUDY],
    base.STUDY: "2e71e75218a32177fffc1c61a62e8e64bd03423ff7e7b4fdb04c7dea030a44cf",
}
ARMS = ("median", "prior", "grid", "reverse", "shift", "local")


def predict(block, train, x, i):
    ids = block["ids"]
    train = train[ids]
    band = block["band"]
    vals = np.asarray(block["intervals"])
    ans = {"prior": fit.vote.mode(vals, block["center"])}
    for name, b in (
        ("grid", None),
        ("reverse", 3 - band),
        ("shift", band),
        ("local", band),
    ):
        idx = fit.vote.neighbors(train, x[i % 500 if name == "shift" else i - 1], b)
        ans[name] = fit.vote.mode(vals[idx], block["center"])
    return ans


def generate(i, items, sig, m, groups, train, x):
    gen, axis = items
    if axis["input"][pred.STUDY] != sig[pred.STUDY]:
        raise ValueError("Changed plan")
    plan = gen["plans"]["global"]
    baseline = plan["operations"]
    stored = axis["results"]["own"]
    slots = base.axis.addresses(plan, m)
    if stored["codes"]["median"] != baseline or stored["slots"] != list(
        map(list, slots)
    ):
        raise ValueError("Address drift")
    codes = {k: [] for k in ARMS}
    votes = {}
    variable = []
    for (h, j, t), op in zip(slots, baseline, strict=True):
        types, logs, _ = m["bank"][h][j]
        c = types[t]
        if base.axis.code(c, logs[t]) != op:
            raise ValueError("Changed median")
        variable.append(int(c in (5, 6)))
        if variable[-1]:
            role = fit.vote.donor(c, m["flat_vocab"][h][t][2])
            key = f"{h}_{j}_{role}"
            if key not in votes:
                votes[key] = predict(groups[key], train, x, i)
        for k in ARMS:
            value = op
            if variable[-1] and k != "median":
                z = votes[key][k][0]
                if z is not None:
                    if op[:2] != ["gather", c - 5] or not 1.1 <= z <= 3:
                        raise ValueError("Type, donor or range")
                    value = [*op[:2], z]
            codes[k].append(value)
    return {"codes": codes, "variable": variable, "votes": votes}


def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    f = root / fit.STUDY
    fit.check(f, "all")
    _, _, cfg = fit.reg.backbone(features, data, serial, plain, "val")
    if read(f / "protocol.json") != fit.stamp(
        features, data, paired, root, tower, cells, cfg
    ):
        raise ValueError("Training drift")
    d = root / "regional_fit/all"
    if digest(d / "done.json") != pred.dec.FIT:
        raise ValueError("Vocabulary drift")
    m = read(d / "done.json")
    m["flat_vocab"] = [q for block in m["vocab"] for q in block]
    test, _ = fit.reg.visual(features, tower, cells, "val", 500, fit.state(d, m))
    x = test[:, -fit.reg.D :].numpy()
    train = np.load(f / "all/grid.npy", allow_pickle=False)
    groups = read(f / "all/votes.json")
    tag = {
        "archives": ARCHIVES,
        "fit": digest(f / "all/done.json"),
        "code": digest(Path(__file__)),
        "spec": digest(fit.SPEC),
        "paired": cfg["paired"],
        "helpers": [
            digest(Path(module.__file__)) for module in (base, base.axis, pred.store)
        ],
    }
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: generate(i, items, sig, m, groups, train, x),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in pred.train.height.ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
