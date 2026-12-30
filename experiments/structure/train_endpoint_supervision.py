"""Match the original joint boundary fit and vary the endpoint supervision."""

import argparse
import json
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from predict_stitch_program import digest, read, record_json

from experiments.structure import endpoint_supervision as loss
from experiments.structure import operation_contours as shape
from experiments.structure import train_incident as prior
from sewable.gen.train import target_of

height = prior.height
reg = prior.reg
SPEC = Path("docs/endpoint-supervision.md")
STUDY = "endpoint_supervision_fit"
ARMS = loss.ARMS


def stamp(root, features, tower, cells, cfg):
    return {
        "controls": prior.controls.stamp(root, features, tower, cells, cfg),
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "loss": digest(Path(loss.__file__)),
        "optimizer": digest(Path(prior.__file__)),
        "helpers": [
            digest(Path(x.__file__))
            for x in (loss.energy, loss.energy.degree, prior.incident, shape)
        ],
    }


def verify(paired, bundles, y):
    src = paired / "program.train.jsonl"
    if read(paired / "paired.json")["train"]["program"]["sha256"] != digest(src):
        raise ValueError("Training program drift")
    totals = 0
    for ids, row in zip(y.tolist(), islice(records(src), len(y)), strict=True):
        obj = json.loads(target_of(row))
        words = shape.labels(obj, obj.pop("relations"))
        truth = sorted(
            (name, j, r) for name, w in words.items() for j, r in enumerate(w) if r >= 0
        )
        actual = sorted(a for k in ids for a in bundles[k])
        if row["split"] != "train" or truth != actual:
            raise ValueError("Endpoint role drift")
        totals += len(actual)
    return totals


def run(features, data, serial, plain, paired, root, tower, cells, first):
    reg.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, _, cfg = reg.backbone(features, data, serial, plain, "train")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    record_json(out / "protocol.json", stamp(root, features, tower, cells, cfg))
    h = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != h or pilot["n"] != 128 or set(pilot["fits"]) != set(ARMS):
            raise ValueError("Missing pilot")
    path = out / ("first" if first else "all")
    path.mkdir(exist_ok=True)
    ref = read(root / height.STUDY / path.name / "done.json")
    n = 128 if first else 10000
    keys, vocab, y, offsets = reg.train_rows(data, paired, cfg, n)
    anchors, bands = height.locate(paired, keys, n)
    x, state = reg.visual(features, tower, cells, "train", n)
    hist = root / "regional_fit" / path.name
    if (
        ref["n"] != n
        or ref["bands"] != bands
        or ref["anchors"] != anchors
        or len(ref["orders"]) != (2 if first else 18)
        or any(
            digest(hist / (k + ".npy")) != ref["state"][k]
            or not np.array_equal(v, np.load(hist / (k + ".npy"), allow_pickle=False))
            for k, v in state.items()
        )
    ):
        raise ValueError("Height, order or image drift")
    direct = list(map(len, vocab))
    m = read(hist / "done.json")
    if reg.compact([keys, vocab]) != reg.compact([m["keys"], m["vocab"]]):
        raise ValueError("Different structural options")
    parent = torch.tensor(m["parent"])
    width = m["width"]
    if sum(direct) != len(m["bank"]) or set(parent.tolist()) != set(range(sum(direct))):
        raise ValueError("Not a refinement")
    if (
        digest(data / "program.npy")
        != read(data / "protocol.json")["files"]["program.npy"]
    ):
        raise ValueError("Declaration drift")
    with np.load(data / "shapes.npz", allow_pickle=False) as s:
        bank, sz, idx, labels, stats = reg.refine(
            keys,
            vocab,
            y,
            offsets,
            s["steps"][:, 0],
            np.load(data / "program.npy", allow_pickle=False),
        )
    if (
        sz != width
        or not torch.equal(idx, parent)
        or reg.compact(bank) != reg.compact(m["bank"])
        or stats != m["stats"]
        or not torch.equal(parent[labels["shuffled"]], y)
    ):
        raise ValueError("Changed shuffle")
    if not torch.equal(parent[labels["typed"]], y):
        raise ValueError("Wrong structure")
    bundles = loss.events(keys, vocab, bank, parent)
    endpoints = verify(paired, bundles, labels["typed"])
    obj = loss.Objective(keys, vocab, width, labels["typed"], parent, bundles)
    sizes = {
        "endpoints": endpoints,
        "fields": obj.field.sizes,
        "categories": len(obj.dist["joint"]),
        "panels": obj.size,
        "thresholds": obj.d,
        "stitches": int(obj.count.sum()),
    }
    if endpoints != 2 * sizes["stitches"] or sizes["stitches"] != (
        3971 if first else 301662
    ):
        raise ValueError("Stitch count drift")
    print(sizes, flush=True)
    fits = {
        a: prior.fit(path, a, width, bands, x, obj, offsets, ref["orders"], h, ref)
        for a in ARMS
    }
    record_json(
        path / "done.json",
        {
            "source": h,
            "n": n,
            "fits": fits,
            "bands": bands,
            "direct": direct,
            "orders": ref["orders"],
            "stats": stats,
            "sizes": sizes,
        },
    )
    print(digest(path / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in height.ARGS:
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
