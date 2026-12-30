"""Bind learned total predictions to whole vectors of instructions without labels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import command_total_plans as gen
from experiments.structure import train_command_counts as fit

parent = gen.parent
pred = gen.pred
store = gen.store
STUDY = "command_count_plans"
PLANS = "c2413fc04ab648a86f0b7d75f5e52f8800fa49e4fe02d2dbdf10315bc343d1a4"
ARMS = (*fit.ARMS, "shift")


def choose(states, classes, scores):
    allowed = fit.relative(states)
    supported = [
        (scores[j], v)
        for j, k in enumerate(classes)
        if (v := allowed.get(tuple(k))) is not None
    ]
    if not supported:
        return None
    return max(supported, key=lambda pair: pair[0])[1]


def restore(root, features, data, serial, plain, tower, cells, trained):
    path = root / fit.STUDY / "all"
    _, _, cfg = pred.dec.backbone(features, data, serial, plain, "val")
    info = fit.stamp(root, features, tower, cells, cfg)
    record = read(path / "done.json")
    prior = root / "regional_fit/all"
    m = read(prior / "done.json")
    if (
        digest(path / "done.json") != trained
        or read(path.parent / "protocol.json") != info
        or record["source"] != digest(path.parent / "protocol.json")
        or record["n"] != 10000
        or record["orders"] != cfg["orders"]
        or digest(prior / "done.json") != pred.dec.FIT
        or record["direct"] != list(map(len, m["vocab"]))
        or record["classes"] != sorted(record["classes"])
        or any(
            digest(prior / (k + ".npy")) != record["state"][k] for k in ("mean", "std")
        )
        or read(root / gen.STUDY / "protocol.json")["paired"] != cfg["paired"]
    ):
        raise ValueError("Drift in training or features")
    state = {
        k: np.load(prior / (k + ".npy"), allow_pickle=False) for k in ("mean", "std")
    }
    x, _ = fit.reg.visual(features, tower, cells, "val", 500, state)
    nets = {}
    for k in fit.ARMS:
        f = record["fits"][k]
        file = path / (k + ".pt")
        net = fit.make(record["sizes"])
        if digest(file) != f["hash"] or fit.reg.parameters(net) != f["initial"]:
            raise ValueError("Wrong weights")
        net.load_state_dict(torch.load(file, map_location="cpu", weights_only=True))
        if fit.reg.parameters(net) != f["trained"]:
            raise ValueError("Restored model drift")
        nets[k] = net.eval()
    return m, nets, x, record, cfg["paired"]


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, trained, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, nets, x, record, paired = restore(
        root, features, data, serial, plain, tower, cells, trained
    )
    reader = gen.Reader(m)
    options = fit.option_counts(m["bank"])
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(fit.SPEC),
        "fit": trained,
        "archives": {pred.STUDY: parent.PLANS, gen.STUDY: PLANS},
        "paired": paired,
        "modules": [digest(Path(q.__file__)) for q in (fit, gen, parent, pred, store)],
        "helpers": gen.signature(("plan_typed_links", "train_regional_programs")),
    }

    def generate(i, items, sig):
        base, row = items
        if row["input"][pred.STUDY] != sig[pred.STUDY]:
            raise ValueError("Layout mismatch")
        plan = base["plans"]["joint"]
        menus = reader.options(plan, row["logits"])
        local, _, states = gen.paths(menus)
        picks = reader.dec.offsets[:-1] + plan["picks"]
        if (
            fit.feasible(options, picks) != set(states)
            or reader.expand(plan, menus, local) != row["type"]
        ):
            raise ValueError("Count space or control drift")
        z = fit.encode(torch.from_numpy(picks[None]), record["direct"])
        a = x[[i - 1]]
        s = x[[(i - 1 + 250) % 500]]
        logits = {
            "aligned": nets["aligned"](a, z),
            "layout": nets["layout"](torch.zeros_like(a), z),
            "shift": nets["aligned"](s, z),
        }
        outputs = {}
        for arm, y in logits.items():
            if not torch.isfinite(y).all():
                raise ValueError("Nonfinite logits")
            count = choose(states, record["classes"], y[0].tolist())
            path = states[count][2] if count is not None else local
            outputs[arm] = reader.expand(plan, menus, path)
        return {"outputs": outputs, "fallback": int(count is None)}

    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("trained")
    p.add_argument("--full", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
