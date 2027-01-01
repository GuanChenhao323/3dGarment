"""Four matched allocations of a learned image-specific count distribution."""

import argparse
from pathlib import Path

import decode_regional_programs as dec
import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import draw_supervision as store
from experiments.structure import fit_count_prefix as train

STUDY = "count_prefix_draw"
ARMS = ("triple", "expanded", "hidden", "five")
FIELDS = {"triple": 3, "hidden": 3, "expanded": 5, "five": 5, "empty": 0}


def requests(classes, prediction, i):
    codes = {}
    for k in ARMS:
        ranking = "expanded" if k in ("triple", "expanded") else "five"
        codes[k] = [
            tuple(classes[j][: FIELDS[k]]) for j in prediction[ranking][i].tolist()
        ]
    if len(set(codes["triple"])) != 4 or len(set(codes["five"])) != 4:
        raise ValueError("Count order changed")
    return {**codes, "empty": [()]}


def legal(search, z):
    fine, broad = search.costs(z)
    raw = np.asarray(
        [
            a + int(np.argmin(fine[a:b]))
            for a, b in zip(search.offsets[:-1], search.offsets[1:], strict=True)
        ]
    )
    totals = np.asarray(search.A[:, raw].sum(axis=1)).reshape(-1)
    if np.all(totals >= search.lo) and np.all(totals <= search.hi):
        ids = raw
    else:
        ids, err = search.next_plan(fine, np.empty((0, len(fine)), dtype=bool), 0.0)
        if err is not None:
            return {"failure": err}
    v = search.unpack(ids, fine, broad)
    return {
        "picks": v["picks"],
        "actions": v["actions"],
        "mismatch": 0,
        "regret": round(v["fine"], 7),
    }


def predict(model, x, h, search, m, request):
    keys = list(dict.fromkeys(u for group in request.values() for u in group))
    counts = torch.tensor([list(v) + [0] * (5 - len(v)) for v in keys])
    extent = torch.tensor(list(map(len, keys)))
    scores = model.layout(
        x.expand(len(keys), -1), h.expand(len(keys), -1), counts, extent
    )
    merged = dec.pool(scores, torch.tensor(m["parent"]), len(m["bank"]))
    if not torch.isfinite(scores).all() or not torch.isfinite(merged).all():
        raise ValueError("Invalid logits")
    entries = []
    for code, raw, z in zip(keys, scores.numpy(), merged.numpy(), strict=True):
        plan = dec.attach(search, legal(search, z), m["bank"], raw)
        dec.check(search, m["bank"], plan, raw, z)
        entries.append({"code": list(code), "plan": plan})
    return {
        "address": {k: [keys.index(u) for u in v] for k, v in request.items()},
        "entries": entries,
    }


def load(root, features, data, serial, plain, tower, cells, trained):
    _, _, cfg = train.reg.backbone(features, data, serial, plain, "val")
    folder = root / train.STUDY
    meta = read(folder / "protocol.json")
    path = folder / "all"
    info = read(path / "done.json")
    m, parent = train.inventory(root, "all")
    if not (
        digest(path / "done.json") == trained
        and info["source"] == digest(folder / "protocol.json")
        and info["checkpoint"] == digest(path / "prefix.pt")
        and meta["code"] == digest(Path(train.__file__))
        and meta["spec"] == digest(train.SPEC)
        and meta["inputs"] == train.height.stamp(root, features, tower, cells, cfg)
        and meta["height"] == digest(Path(train.height.__file__))
        and info["n"] == 10000
        and len(info["loss"]) == 18
    ):
        raise ValueError("Source mismatch")
    state = {
        k: np.load(root / "regional_fit/all" / (k + ".npy"), allow_pickle=False)
        for k in ("mean", "std")
    }
    if any(
        digest(root / "regional_fit/all" / (k + ".npy")) != m["state"][k] for k in state
    ):
        raise ValueError("Feature drift")
    x, _ = train.reg.visual(features, tower, cells, "val", 500, state)
    model = train.Generator(m["width"], parent["bands"], torch.tensor(info["classes"]))
    model.load_state_dict(
        torch.load(path / "prefix.pt", map_location="cpu", weights_only=True)
    )
    if train.reg.parameters(model) != info["final"]:
        raise ValueError("Weights changed")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    return cfg["paired"], model.eval(), m, dec.Search(keys, vocab), x


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, trained, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    paired, model, m, search, x = load(
        root, features, data, serial, plain, tower, cells, trained
    )
    h = model.image(x)
    z = model.classifier(h)
    if not torch.isfinite(z).all():
        raise ValueError("Nonfinite class distribution")
    choices = train.choices(z, model.counts)
    classes = model.counts.tolist()
    tag = {
        "code": digest(Path(__file__)),
        "trained": trained,
        "paired": paired,
        "archives": {},
        "spec": digest(train.SPEC),
        "helpers": dec.signature(
            (
                "decode_regional_programs",
                "plan_typed_links",
                "decode_boundary_bundles",
                "propose_bundle_graphs",
                "train_typed_links",
                "read_bundle_roles",
            )
        ),
    }

    def process(i, items, sig):
        r = requests(classes, choices, i - 1)
        return predict(model, x[i - 1 : i], h[i - 1 : i], search, m, r)

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in train.height.ARGS:
        if k != "paired":
            p.add_argument(k, type=Path)
    p.add_argument("trained")
    for k in ("--full", "--published"):
        p.add_argument(k, action="store_true")
    run(**vars(p.parse_args()))
