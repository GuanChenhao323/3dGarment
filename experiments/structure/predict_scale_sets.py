"""Predict all scale indices on the frozen Aligned instructions before scoring."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_bundle_axis import addresses, code
from predict_stitch_program import digest, read

from experiments.structure import command_total_plans as gen
from experiments.structure import posterior_scale_search as exact
from experiments.structure import train_scale_sets as fit

parent = gen.parent
pred = gen.pred
store = gen.store
STUDY = "scale_set_exact"
PLANS = "c2413fc04ab648a86f0b7d75f5e52f8800fa49e4fe02d2dbdf10315bc343d1a4"
ARMS = ("median", "frequency", *fit.ARMS, "shift", "marginal")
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


def allocate(plan, aligned, m, grids):
    slots = addresses({**plan, "operations": aligned}, m)
    active = sorted({(h, j) for h, j, _ in slots if (h, j) in grids})
    return slots, active


def emit(aligned, groups, choices, grids, m):
    slots, active = groups
    selected = dict(zip(active, choices, strict=True))
    out = []
    for op, (h, j, t) in zip(aligned, slots, strict=True):
        types, logs, _ = m["bank"][h][j]
        if code(types[t], logs[t]) != op:
            raise ValueError("Wrong initial role or median")
        key = h, j
        if key not in selected or t not in grids[key][0]:
            out.append(op)
            continue
        ix = selected[key]
        if not 0 <= ix < 32:
            raise ValueError("Index out of range")
        v = code(types[t], grids[key][1][ix])
        if not op or op[:2] != v[:2] or (ix == 0 and v != op):
            raise ValueError("Command identity drift")
        out.append(v)
    return out


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, trained, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    m, nets, x, record, h = restore(
        root, features, data, serial, plain, tower, cells, trained
    )
    grids = fit.law.catalog(root, data, {"paired": h}, m)
    lookup = {k: i for i, k in enumerate(grids)}
    matrix = fit.law.accept_matrix(record["classes"])
    offsets = np.cumsum([0, *record["direct"]])[:-1]
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(fit.SPEC),
        "fit": trained,
        "paired": h,
        "archives": {pred.STUDY: parent.PLANS, COUNT: SEALED},
        "modules": [
            digest(Path(q.__file__)) for q in (fit, fit.law, fit.law.law, store, exact)
        ],
        "helpers": gen.signature(
            ("predict_bundle_axis", "predict_scale_reader", "read_bundle_roles")
        ),
    }

    def generate(i, items, sig):
        base, c = items
        if c["input"][pred.STUDY] != sig[pred.STUDY]:
            raise ValueError("Unpaired count source")
        plan = base["plans"]["joint"]
        aligned = c["outputs"]["aligned"]
        groups = allocate(plan, aligned, m, grids)
        ids = torch.tensor([[lookup[key] for key in groups[1]]], dtype=torch.long)
        picks = offsets + plan["picks"]
        z = fit.encode(torch.from_numpy(picks[None]), record["direct"])
        a = x[[i - 1]]
        choices = {
            "median": [0] * ids.numel(),
            "frequency": [record["frequency"][j] for j in ids[0].tolist()],
        }
        nodes = {}
        for arm in (*fit.ARMS, "shift"):
            v = (
                x[[(i - 1 + 250) % 500]]
                if arm == "shift"
                else (torch.zeros_like(a) if arm == "layout" else a)
            )
            w, p, _, j = nets[arm if arm != "shift" else "joint"](v, z, ids)
            if j.tolist() != list(range(ids.numel())):
                raise ValueError("Reordered local positions")
            w = w[0].double().log_softmax(0).numpy()
            scores = list(p.double().softmax(2).numpy() @ matrix)
            pick, visits = exact.choose(w, scores, arm == "independent")
            choices[arm] = list(pick)
            nodes[arm] = visits
            if arm == "joint":
                marginal = fit.law.choose(w, scores, True)[0]
                choices["marginal"] = list(marginal)

                def value(path, w=w, scores=scores):
                    return (
                        np.exp(w)
                        @ np.prod(
                            [s[:, k] for k, s in zip(path, scores, strict=True)], axis=0
                        )
                        if scores
                        else 1.0
                    )

                if any(value(path) > value(pick) + 1e-10 for path in choices.values()):
                    raise ValueError("Cheaper candidate")
        out = {k: emit(aligned, groups, choices[k], grids, m) for k in ARMS}
        if out["median"] != aligned:
            raise ValueError("Wrong baseline")
        return {"outputs": out, "choices": choices, "nodes": nodes}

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
