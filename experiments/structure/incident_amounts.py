"""Keep every bundle label frozen while crossing three sources of amounts."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import incident_transfer as prev

STUDY = "incident_amounts"
SPEC = Path("docs/incident-amounts.md")
LABELS = ("height", "pair", "incident", "both")
SOURCES = ("median", "image", "layout")
ARMS = tuple(a + "_" + k for a in LABELS for k in SOURCES)
base = prev.layout
store = prev.store


def cross(items, sig, s, bank, layouts, total, books):
    h, q, d, l = items
    if not (
        len({r["rank"] for r in items}) == 1
        and all(r["input"][base.HEIGHT] == sig[base.HEIGHT] for r in (q, d, l))
        and l["input"][base.prev.STUDY]
        == d["input"][base.prev.STUDY]
        == sig[base.prev.STUDY]
    ):
        raise ValueError("Archive mismatch")
    p = h["plans"]["height"]
    locked = base.prev.reconstruct(s, bank, p, q["rows"])["locked"]
    x = np.asarray(p["picks"])
    sim = base.similarity(layouts, total, (s.offsets[:-1] + x)[x > 0])
    result = {k: [None] * len(p["operations"]) for k in ARMS}
    cache = {}
    for t, (r, (addr, choice)) in enumerate(zip(q["rows"], l["labels"], strict=True)):
        if addr != r["idx"]:
            raise ValueError("Address changed")
        keys = (
            r["orig"],
            d["choices"]["pair"][t],
            d["choices"]["incident"][t],
            choice[base.ARMS.index("both")],
        )
        for label, j in zip(LABELS, keys, strict=True):
            c, center, _ = bank[addr][j]
            code = tuple(c)
            if code not in cache:
                cache[code] = books[code].winners(sim)
            v = books[code].resolve(center, cache[code])[1]
            for source, logs in zip(
                SOURCES, (center, r["votes"][j][1][1], v), strict=True
            ):
                ops = base.prev.old.commands(c, logs)
                for idx, op in zip(r["slots"], ops, strict=True):
                    result[label + "_" + source][idx] = op
    for k, ops in result.items():
        label = k.split("_")[0]
        if None in ops or list(map(prev.role, ops)) != list(
            map(prev.role, result[label + "_median"])
        ):
            raise ValueError("Role changed")
    anchor = {
        "height_median": p["operations"],
        "height_image": locked,
        "pair_median": d["commands"]["pair_mix"],
        "incident_median": d["commands"]["incident_mix"],
        "both_layout": l["commands"]["both"],
    }
    if any(result[k] != ops for k, ops in anchor.items()):
        raise ValueError("Changed frozen decision")
    return {"commands": result}


def run(root, paired, data, full, published):
    torch.set_num_threads(1)
    cfg = read(root / base.prev.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    if not (
        cfg["code"] == digest(Path(base.prev.__file__))
        and read(root / base.prev.old.STUDY / "protocol.json")["training"]
        == base.prev.old.config(paired)
        and cfg["paired"] == digest(paired / "paired.json")
        and digest(path) == base.prev.old.BANK
        and cfg["data"] == digest(data / "protocol.json")
        and all(
            digest(data / x) == read(data / "protocol.json")["files"][x]
            for x in ("shapes.npz", "program.npy")
        )
    ):
        raise ValueError("Different training source")
    m = read(path)
    s = base.prev.old.pred.decoder(m)
    layouts, total, _, books = base.build(s, m, data, paired)
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "paired": cfg["paired"],
        "archives": {
            base.HEIGHT: cfg["archives"][base.HEIGHT],
            base.prev.STUDY: base.PARENT,
            prev.STUDY: "72c24978ec6b738263c65f87de6fa5c651a26de17a882f394f98029872ffa1be",
            base.STUDY: "a5f997aef7b80ef16a7b4d7486660bd067a40c8cd0ce8c37f0ed192247ca5e26",
        },
        "helpers": [digest(Path(v.__file__)) for v in (base, base.prev, prev)],
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: cross(items, sig, s, m["bank"], layouts, total, books),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "data"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
