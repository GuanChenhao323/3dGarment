"""Decode the edge partition fit with Joint's unchanged image-only solver."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import draw_supervision as store
from experiments.structure import predict_boundary_energy as original
from experiments.structure import predict_height_routing as prior
from experiments.structure import train_edge_partition as fit

dec = prior.dec
STUDY = "edge_partition_plans"
CONTROL = "5d878c101f8c7cab746a31102ed467d59144d8a4bcd55612f57e21e3586ad776"


def load_bank(root, features, data, serial, plain, tower, cells, trained):
    path = root / fit.STUDY / "all"
    _, _, cfg = dec.backbone(features, data, serial, plain, "val")
    info = fit.stamp(root, features, tower, cells, cfg)
    record = read(path / "done.json")
    baseline = root / "regional_fit/all"
    m = read(baseline / "done.json")
    if (
        digest(path / "done.json") != trained
        or read(path.parent / "protocol.json") != info
        or record["source"] != digest(path.parent / "protocol.json")
        or record["n"] != 10000
        or any(
            digest(path / (k + ".pt")) != f["hash"] for k, f in record["fits"].items()
        )
        or record["orders"] != cfg["orders"]
        or record["bands"] != read(root / fit.height.STUDY / "all/done.json")["bands"]
        or set(record["fits"]) != set(fit.ARMS)
        or any(
            digest(baseline / (k + ".npy")) != m["state"][k] for k in ("mean", "std")
        )
    ):
        raise ValueError("Training drift")
    state = {
        k: np.load(baseline / (k + ".npy"), allow_pickle=False) for k in ("mean", "std")
    }
    x, _ = fit.reg.visual(features, tower, cells, "val", 500, state)
    parent = torch.tensor(m["parent"])
    scores = {}
    for k in (*fit.ARMS, "joint"):
        model = fit.prior.controls.make(m["width"], record["bands"])
        net = dec.restore(
            model, path if k != "joint" else root / original.fit.STUDY / "all", k
        )
        z = prior.logits(net, x, False)
        if not torch.isfinite(z).all():
            raise ValueError("Nonfinite logits")
        scores[k] = z.numpy(), dec.pool(z, parent, len(m["bank"])).numpy()
    return m, scores, cfg["paired"]


def diagnose(arr, decoder, parent):
    # Measure the bound on frozen scores. Never pass adjusted scores to the decoder.
    parent = torch.tensor(parent)
    group = torch.tensor(decoder.groups)[parent]
    mat = torch.from_numpy(decoder.A[decoder.start :].toarray())[:, parent]
    rule = fit.loss.Balance(mat)
    z = torch.as_tensor(arr, dtype=torch.float64)
    out = []
    old = None
    for i in range(3):
        norm, p = fit.loss.normalize(z, group, len(decoder.keys))
        f = norm.sum(1)
        a, b = rule.mass(p)
        mismatch = (a - b).abs().sum(1)
        if old is not None and (f > old + 1e-8).any():
            raise ValueError("Normalization increased")
        if i == 0:
            first = f
            start = mismatch
        if i < 2:
            z = rule.step(z, p)
        old = f
    for x, y, w in zip(first - f, start, mismatch, strict=True):
        out.append(
            {
                "drop": round(1e6 * x.item()),
                "before": round(1e6 * y.item()),
                "after": round(1e6 * w.item()),
            }
        )
    return out


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, trained, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    m, scores, paired = load_bank(
        root, features, data, serial, plain, tower, cells, trained
    )
    previous = read(root / original.STUDY / "protocol.json")
    if (
        previous["paired"] != paired
        or previous["fit"] != digest(root / original.fit.STUDY / "all/done.json")
        or previous["code"] != digest(Path(original.__file__))
    ):
        raise ValueError("Joint fit drift")
    raw, merged = scores.pop("joint")
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    decoder = dec.Decoder(keys, vocab)
    search = dec.Search(keys, vocab)
    audit = {
        k: diagnose(arr, decoder, m["parent"])
        for k, arr in (("joint", raw), ("balanced", scores["balanced"][0]))
    }
    tag = {
        "code": digest(Path(__file__)),
        "fit": trained,
        "archives": {original.STUDY: CONTROL},
        "spec": digest(fit.SPEC),
        "paired": paired,
        "modules": [
            digest(Path(m.__file__))
            for m in (store, prior, dec, fit, original, fit.loss)
        ],
        "helpers": dec.signature(
            (
                "plan_typed_links",
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "train_typed_links",
                "read_bundle_roles",
            )
        ),
    }

    def generate(i, items, sig):
        generated = prior.predict(i - 1, scores, decoder, search, m["bank"])
        dec.check(
            search, m["bank"], items[0]["plans"]["joint"], raw[i - 1], merged[i - 1]
        )
        return {"plans": generated, "audit": {k: a[i - 1] for k, a in audit.items()}}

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
