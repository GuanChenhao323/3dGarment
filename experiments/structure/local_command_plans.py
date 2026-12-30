"""Rescore legal command sequences from lengths at the initial Free drawing only."""

import argparse
from pathlib import Path

import numpy as np
import project_masked_seams as local
import torch
from predict_bundle_axis import addresses, code
from predict_stitch_program import digest, read

from experiments.structure import predict_command_state as state

STUDY = "local_command_plans"
SPEC = Path("docs/local-command-evidence.md")
BASE = "57decdf4af04acdeb013891e5afa5f0d45ba1a31fde81d1912bb6ec73e8417f5"
ARCHIVES = {
    state.STUDY: BASE,
    state.pred.STUDY: state.parent.PLANS,
    "boundary_geometry": "c9ef49ca4d9d9843587039430f9128fdea83f981bd6e675f2099159a2cdd7c03",
}
ARMS = ("visible", "context", "central", "structure")
fit = state.fit
law = fit.law
store = state.store


def roles(t):
    t = np.asarray(t, dtype=int)
    if (t < 0).any() or (t > 6).any():
        raise ValueError("Bad role")
    return np.where(t > 4, t - 2, t)


def corrections(active, bank, slots, prob):
    # slots map the emitted stitch sequence to the original panel-pair menus.
    table = {j: np.full(len(bank[j][0][0]), -1, dtype=int) for j in active}
    for i, (h, _, t) in enumerate(slots):
        if table[h][t] != -1:
            raise ValueError("Duplicate location")
        table[h][t] = i
    if any((v < 0).any() for v in table.values()):
        raise ValueError("Missing stitch")
    scores = {k: [] for k in ARMS}
    for j, rows in table.items():
        choices = roles([t for t, _, _ in bank[j]])
        z = {k: v[rows, choices].mean(1) for k, v in prob.items()}
        a, b, c = (z[k] for k in ("structure", "context", "visible"))
        for k, v in zip(ARMS, (c - a, b - a, c - b, a), strict=True):
            if not np.isfinite(v).all() or (abs(v) > 1.00000001).any():
                raise ValueError("Invalid local probability")
            scores[k].append(v)
    return scores


def combine(w, menus, offsets):
    shifted = [m + d[None, :] for m, d in zip(menus, offsets, strict=True)]
    winner, _ = law.best(w, shifted)
    value = law.value(w, menus, winner) + sum(
        d[i] for d, i in zip(offsets, winner, strict=True)
    )
    if abs(law.value(w, shifted, winner) - value) > 1e-8:
        raise ValueError("Offset applied twice")
    return winner


@torch.no_grad()
def run(
    features, data, serial, plain, root, tower, cells, paired, source, full, published
):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    cfg = read(root / state.STUDY / "protocol.json")
    m, nets, x, record, h = state.restore(
        root, features, data, serial, plain, tower, cells, cfg["fit"]
    )
    p = source / "paired"
    models = local.load(source / "conditional_amounts", p)
    label = read(p / "paired.json")["train"]["program"]["sha256"]
    if (
        digest(paired / "paired.json") != h
        or read(paired / "paired.json")["train"]["program"]["sha256"] != label
        or cfg["code"] != digest(Path(state.__file__))
        or cfg["paired"] != h
        or read(root / "boundary_geometry/protocol.json")["paired"] != h
    ):
        raise ValueError("Training source drift")
    reader = state.gen.Reader(m)
    classes, codes = law.vocabulary(m)
    if classes != record["classes"]:
        raise ValueError("Changed vocabulary")
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": h,
        "fit": cfg["fit"],
        "labels": label,
        "archives": ARCHIVES,
        "local": local.FIT,
        "modules": [
            digest(Path(k.__file__)) for k in (local, state, store, fit, law, state.gen)
        ],
        "helpers": state.gen.signature(
            (
                "predict_bundle_axis",
                "train_masked_seams",
                "probe_mate_length",
                "plan_typed_links",
            )
        ),
    }

    def generate(i, items, sig):
        earlier, origin, free = items
        if any(
            v["input"][state.pred.STUDY] != sig[state.pred.STUDY]
            for v in (earlier, free)
        ):
            raise ValueError("Different layout")
        plan = origin["plans"]["joint"]
        shared = earlier["outputs"]["shared"]
        start = free["drawing"]
        if start["status"] != "ok":
            return {
                "fallback": 1,
                "outputs": {k: shared for k in ARMS},
                "choices": {k: earlier["choices"]["shared"] for k in ARMS},
            }
        obj = start["geometry"]
        if obj["stitches"] != plan["stitches"]:
            raise ValueError("Changed drawing order")
        f, mask = map(torch.from_numpy, local.features(local.feature_bank(obj)))
        prob = {
            k: models[k](local.hide(f, mask, k)).double().softmax(-1).numpy()
            for k in ("visible", "context", "structure")
        }
        active = reader.active(plan)
        slots = addresses(plan, m)
        deltas = corrections(active, m["bank"], slots, prob)
        picks = reader.dec.offsets[:-1] + plan["picks"]
        z = fit.encode(torch.from_numpy(picks[None]), record["direct"])
        y = nets["shared"](x[[i - 1]], z).double()[0]
        w = y[: law.K].log_softmax(0).numpy()
        values = y[law.K :].reshape(law.K, -1)
        menus = [
            values[:, codes[j]].log_softmax(1).numpy()
            if codes[j]
            else np.zeros((law.K, 1))
            for j in active
        ]
        base, _ = law.best(w, menus)
        if (
            list(base) != earlier["choices"]["shared"]
            or reader.emit(plan, base) != shared
        ):
            raise ValueError("Zero offset replay failed")
        outputs = {}
        choices = {}
        for k, offsets in deltas.items():
            result = combine(w, menus, offsets)
            alt = reader.emit(plan, result)
            lookup = dict(zip(active, result, strict=True))
            for v, (j, _, t) in zip(alt, slots, strict=True):
                labels, logs, _ = m["bank"][j][lookup[j]]
                if code(labels[t], logs[t]) != v:
                    raise ValueError("Mismatched local role")
            outputs[k] = alt
            choices[k] = list(result)
        return {"outputs": outputs, "choices": choices, "fallback": 0}

    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    for k in ("paired", "source"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
