"""Freeze a single ratio question and its destinations without consulting development answers."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import bundle_success as pred

SPEC = Path("docs/one-gather.md")
STUDY = "one_gather"
INPUT = "aeb8923e5aaaaf283f2d45e2efe40a960d70d60d2058998378a6c3ffe2e909d9"
HEIGHT = pred.base.STUDY


def observations(books):
    out = {}
    for (idx, label), book in books.items():
        if len(book.logs) == 1:
            continue
        for j, code in enumerate(book.c):
            if code not in (5, 6):
                continue
            vals = book.amounts[:, j]
            if np.ptp(vals) > 0:
                out[idx, label, j] = {
                    int(i): float(vals[r]) for i, (r,) in book.members.items()
                }
    return out


def together(x, y):
    both = x.keys() & y.keys()
    return len(both) >= 8 and all(abs(x[k] - y[k]) <= 1e-6 for k in both)


def choose(sites, obs):
    if not sites:
        return {"query": None, "tied": [], "all": []}

    def recipients(i):
        x = obs.get(sites[i][0], {})
        return sorted(
            j for j, (a, _) in sites.items() if i == j or together(x, obs.get(a, {}))
        )

    ties = {i: recipients(i) for i in sites}
    i = max(sites, key=lambda k: (len(ties[k]), sites[k][1], -k))
    return {"query": i, "tied": ties[i], "all": sorted(sites)}


def freeze(items, sig, s, bank, obs):
    q, h = items
    if q["input"][HEIGHT] != sig[HEIGHT]:
        raise ValueError("Changed layout")
    p = h["plans"]["height"]
    pred.reconstruct(s, bank, p, q["rows"])
    sites = {}
    for row in q["rows"]:
        idx, k = row["idx"], row["orig"]
        c, center, _ = bank[idx][k]
        for j, (a, op, i) in enumerate(
            zip(c, pred.old.commands(c, center), row["slots"], strict=True)
        ):
            if op != p["operations"][i]:
                raise ValueError("Not the original prediction")
            if a in (5, 6):
                sites[i] = ((idx, k, j), row["probs"][k])
    return choose(sites, obs)


def run(root, paired, data, full, published):
    torch.set_num_threads(1)
    cfg = read(root / pred.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    if not (
        cfg["code"] == digest(Path(pred.__file__))
        and cfg["spec"] == digest(pred.SPEC)
        and cfg["paired"] == digest(paired / "paired.json")
        and cfg["data"] == digest(data / "protocol.json")
        and pred.old.config(paired)
        == read(root / pred.old.STUDY / "protocol.json")["training"]
        and digest(path) == pred.old.BANK
        and all(
            digest(data / x) == read(data / "protocol.json")["files"][x]
            for x in ("shapes.npz", "program.npy")
        )
    ):
        raise ValueError("Changed training inputs")
    m = read(path)
    s = pred.old.pred.decoder(m)
    obs = observations(pred.index(s, m, data, paired)[0])
    print("varying", len(obs), flush=True)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": cfg["paired"],
        "data": cfg["data"],
        "archives": {pred.STUDY: INPUT, HEIGHT: pred.vocabulary.pred.pred.CONTROL},
        "modules": [digest(Path(v.__file__)) for v in (pred, pred.store, pred.old)],
        "bank": digest(path),
    }
    if full:
        pred.store.old.base.check(root / STUDY, "first")
    pred.store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: freeze(items, sig, s, m["bank"], obs),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "data"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
