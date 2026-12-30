"""Decode complete refinement programs on frozen image-generated plans."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import command_total_plans as gen
from experiments.structure import train_command_state as fit

parent = gen.parent
pred = gen.pred
store = gen.store
STUDY = "command_state_plans"
PLANS = "c2413fc04ab648a86f0b7d75f5e52f8800fa49e4fe02d2dbdf10315bc343d1a4"
ARMS = (*fit.ARMS, "shift", "marginal")
COUNT = "command_count_plans"
SEALED = "53c7b1e78a95e6a2d1d1d558e68aa31a9a12d119edfba2aab4691a00bbd9332e"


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
    classes, codes = fit.law.vocabulary(m)
    if classes != record["classes"] or len(classes) != 505:
        raise ValueError("Class drift")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(fit.SPEC),
        "fit": trained,
        "archives": {pred.STUDY: parent.PLANS, gen.STUDY: PLANS, COUNT: SEALED},
        "paired": paired,
        "modules": [
            digest(Path(q.__file__))
            for q in (fit, fit.law, fit.counts, gen, parent, pred, store)
        ],
        "helpers": gen.signature(("plan_typed_links", "train_regional_programs")),
    }

    def generate(i, items, sig):
        base, row, prior = items
        if (
            row["input"][pred.STUDY] != sig[pred.STUDY]
            or prior["input"][pred.STUDY] != sig[pred.STUDY]
            or prior["input"][gen.STUDY] != sig[gen.STUDY]
        ):
            raise ValueError("Layout mismatch")
        plan = base["plans"]["joint"]
        active = reader.active(plan)
        mode = [int(np.argmax([v[2] for v in m["bank"][j]])) for j in active]
        if (
            reader.emit(plan, mode) != plan["mode"]
            or reader.emit(plan, [int(np.argmax(q)) for q in row["logits"]])
            != plan["operations"]
        ):
            raise ValueError("Original commands changed")
        picks = reader.dec.offsets[:-1] + plan["picks"]
        z = fit.encode(torch.from_numpy(picks[None]), record["direct"])
        a = x[[i - 1]]
        logits = {
            k: nets[k](torch.zeros_like(a) if k == "layout" else a, z) for k in fit.ARMS
        }
        logits["shift"] = nets["shared"](x[[(i - 1 + 250) % 500]], z)
        logits["marginal"] = logits["shared"]
        outputs = {}
        choices = {}
        visited = {}
        for arm, v in logits.items():
            if not torch.isfinite(v).all():
                raise ValueError("Nonfinite logits")
            w = normalize(v[0, : fit.law.K].double().numpy())
            values = v[0, fit.law.K :].double().numpy().reshape(fit.law.K, -1)
            menus = [
                normalize(values[:, codes[j]]) if codes[j] else np.zeros((fit.law.K, 1))
                for j in active
            ]
            if arm in ("independent", "marginal"):
                ix = fit.law.marginal(w, menus)
            else:
                ix, visited[arm] = fit.law.best(w, menus)
            outputs[arm] = reader.emit(plan, ix)
            choices[arm] = list(ix)
        return {"outputs": outputs, "choices": choices, "visited": visited}

    def normalize(v):
        return v - np.logaddexp.reduce(v, axis=-1, keepdims=True)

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
