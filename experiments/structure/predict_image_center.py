"""Contrast structural scores with training-image means without changing commands."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import predict_observed_graph as backend

original = backend.original
prior = backend.prior
fit = original.fit
store = backend.store
dec = backend.dec
CONTROL = backend.CONTROL
STUDY = "image_center_plans"
SPEC = Path("docs/image-rival-margin.md")


def correct(z, mu, counts):
    if not (
        mu.shape == counts.shape == z.shape[1:]
        and np.all(counts >= 0)
        and all(np.isfinite(t).all() for t in (mu, z, counts))
    ):
        raise ValueError("Invalid structural input")
    # Per-slot log normalizers are constant across feasible assignments.
    return {
        "center": z.astype(np.float64) - mu / 8,
        "frequency": z.astype(np.float64) - np.log(counts + 0.5) / 8,
    }


def means(net, x, parent, size):
    if len(x) != 10000:
        raise ValueError("Training denominator")
    total = torch.zeros(size, dtype=torch.float64)
    for block in x.split(112):
        z = net.net(block, block)
        total += dec.pool(z, parent, size).double().sum(0)
    return (total / len(x)).numpy()


def coefficients(features, data, serial, plain, paired, root, tower, cells, m):
    _, _, cfg = dec.backbone(features, data, serial, plain, "train")
    keys, vocab, y, _ = fit.reg.train_rows(data, paired, cfg, 10000)
    if fit.reg.compact([keys, vocab]) != fit.reg.compact([m["keys"], m["vocab"]]):
        raise ValueError("Wrong vocabulary")
    n = len(m["bank"])
    counts = np.bincount(y.numpy().reshape(-1), minlength=n)
    if not np.all(
        np.add.reduceat(counts, np.cumsum([0] + list(map(len, vocab[:-1])))) == 10000
    ):
        raise ValueError("Invalid counts")
    x, state = fit.reg.visual(features, tower, cells, "train", 10000)
    if any(
        not np.array_equal(
            v, np.load(root / "regional_fit/all" / (k + ".npy"), allow_pickle=False)
        )
        for k, v in state.items()
    ):
        raise ValueError("Image drift")
    path = root / fit.STUDY / "all"
    record = read(path / "done.json")
    net = dec.restore(
        fit.prior.controls.make(m["width"], record["bands"]), path, "joint"
    )
    return means(net, x, torch.tensor(m["parent"]), n), counts


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = read(root / original.STUDY / "protocol.json")
    m, old, h = original.load_bank(
        root, features, data, serial, plain, tower, cells, src["fit"]
    )
    if (
        src["paired"] != h
        or h != digest(paired / "paired.json")
        or src["code"] != digest(Path(original.__file__))
    ):
        raise ValueError("Joint drift")
    raw, z = old["joint"]
    mu, counts = coefficients(
        features, data, serial, plain, paired, root, tower, cells, m
    )
    scores = {k: (raw, w) for k, w in correct(z, mu, counts).items()}
    keys = list(map(tuple, m["keys"]))
    vocab = [
        [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
        for k, s in zip(keys, m["vocab"], strict=True)
    ]
    decoder = dec.Decoder(keys, vocab)
    search = dec.Search(keys, vocab)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": h,
        "fit": src["fit"],
        "coefficients": [hashlib.sha256(a.tobytes()).hexdigest() for a in (mu, counts)],
        "archives": {original.STUDY: CONTROL},
        "modules": [
            digest(Path(mod.__file__))
            for mod in (fit, original, dec, backend, prior, store, fit.reg)
        ],
        "helpers": src["helpers"],
    }

    def generate(i, items, sig):
        v = items[0]["plans"]["joint"]
        dec.check(search, m["bank"], v, raw[i - 1], z[i - 1])
        result = prior.predict(i - 1, scores, decoder, search, m["bank"])
        for plan in result.values():
            if (
                "actions" in plan
                and v.get("picks") == plan["picks"]
                and plan["operations"] != v["operations"]
            ):
                raise ValueError("Command drift")
        return {"plans": result}

    store.stage(root, STUDY, tag, full, published, generate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in fit.height.ARGS:
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
