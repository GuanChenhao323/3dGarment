"""Read operations on fixed named graphs and replay the autonomous control for every image."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import predict_command_counts as counts
from experiments.structure import predict_command_state as state
from experiments.structure import supplied_connectivity as old

store = state.store
SPEC = Path("docs/shared-state-intervention.md")
STUDY = "state_intervention"
SOURCE = "165ff521f5308ce9bc68af407460fe11199237bd08a05b92476c36e7d8763e06"
fit = state.fit


def replay(reader, m, codes, nets, aligned, x, i, plan, local):
    active = reader.active(plan)
    picks = reader.dec.offsets[:-1] + plan["picks"]
    z = fit.encode(torch.from_numpy(picks[None]), list(map(len, m["vocab"])))
    a = x[[i - 1]]
    menus = reader.options(plan, reader.extract(plan, local))
    default, _, states = state.gen.paths(menus)
    model, classes = aligned
    predicted = counts.choose(states, classes, model(a, z)[0].tolist())
    path = states[predicted][2] if predicted is not None else default
    out = {
        "emitted": plan["operations"],
        "mode": plan["mode"],
        "aligned": reader.expand(plan, menus, path),
    }
    for arm in (*fit.ARMS, "shift"):
        net = nets["shared" if arm == "shift" else arm]
        visual = (
            x[[(i - 1 + 250) % 500]]
            if arm == "shift"
            else (torch.zeros_like(a) if arm == "layout" else a)
        )
        y = net(visual, z).double()[0]
        w = y[: fit.law.K].log_softmax(0).numpy()
        scores = y[fit.law.K :].reshape(fit.law.K, -1)
        choices = [
            scores[:, codes[j]].log_softmax(1).numpy()
            if codes[j]
            else np.zeros((fit.law.K, 1))
            for j in active
        ]
        pick = fit.law.marginal(w, choices)
        if arm == "shared":
            out["marginal"] = reader.emit(plan, pick)
        if arm != "independent":
            pick, _ = fit.law.best(w, choices)
        out[arm] = reader.emit(plan, pick)
    return {"outputs": out, "fallback": int(predicted is None)}


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, receipt, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    args = (root, features, data, serial, plain, tower, cells)
    source = read(root / state.STUDY / "protocol.json")
    prior = read(root / counts.STUDY / "protocol.json")
    m, nets, x, record, h = state.restore(*args, source["fit"])
    c, models, other, info, key = counts.restore(*args, prior["fit"])
    d, bank, pair = state.pred.load_bank(*args, state.parent.FIT)
    classes, codes = fit.law.vocabulary(m)
    if (
        m != c
        or m != d
        or record["classes"] != classes
        or not torch.equal(x, other)
        or not h == key == pair
        or source["code"] != digest(Path(state.__file__))
        or prior["code"] != digest(Path(counts.__file__))
        or read(root / old.STUDY / "protocol.json")["paired"] != h
    ):
        raise ValueError("Models changed")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": h,
        "archives": {
            state.STUDY: receipt,
            state.pred.STUDY: state.parent.PLANS,
            counts.STUDY: state.SEALED,
            old.STUDY: SOURCE,
        },
        "fits": [source["fit"], prior["fit"], state.parent.FIT],
        "modules": [
            digest(Path(k.__file__))
            for k in (state, counts, fit, fit.law, store, state.gen, old)
        ],
    }
    reader = state.gen.Reader(m)

    def compute(i, plan):
        return replay(
            reader,
            m,
            codes,
            nets,
            (models["aligned"], info["classes"]),
            x,
            i,
            plan,
            bank["joint"][0][i - 1],
        )

    def checksum(v):
        return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()

    arc = store.old.bind(root / old.STUDY, SOURCE)
    pilot = {}
    for i in range(1, 501):
        b = store.old.checked(root / old.STUDY, arc, i)
        if b["novel"]:
            pilot[str(i)] = checksum(compute(i, b["plans"]["graph_joint"]))
            if len(pilot) == 8:
                break
    if len(pilot) != 8:
        raise ValueError("Incomplete prefix")
    tag["pilot"] = pilot

    def generate(i, items, sig):
        pred, control, a, b = items
        key = state.pred.STUDY
        if (
            pred["input"][key] != sig[key]
            or a["input"][key] != sig[key]
            or pred["input"][counts.STUDY] != sig[counts.STUDY]
        ):
            raise ValueError("Case mismatch")
        v = control["plans"]["joint"]
        ref = {
            "emitted": v["operations"],
            "mode": v["mode"],
            "aligned": a["outputs"]["aligned"],
            **pred["outputs"],
        }
        if compute(i, v) != {"outputs": ref, "fallback": a["fallback"]}:
            raise ValueError("Autonomous commands changed")
        if not b["novel"]:
            return {"novel": False}
        out = compute(i, b["plans"]["graph_joint"])
        if str(i) in pilot and checksum(out) != pilot[str(i)]:
            raise ValueError("Pilot drift")
        return {"novel": True, **out}

    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("receipt")
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
