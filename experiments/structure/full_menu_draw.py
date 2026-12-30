"""Decode one autonomous cover under each frozen local utility before joining scores."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import graph_confidence as closed

vote = closed.vote
prior = closed.prior
boundary = closed.boundary
dec = prior.dec
store = vote.store
STUDY = "full_menu_draw"
SPEC = Path("docs/full-menu-recovery.md")
ARMS = ("product", "mixture", "detail", "count", "restricted", "typed")


def categories(keys, vocab):
    ids = {}
    classes = []
    for t, (k, options) in enumerate(zip(keys, vocab, strict=True)):
        for v in options:
            n = -1 if not v else sum(v) if len(k) == 1 else len(v)
            classes.append(ids.setdefault((t, n), len(ids)))
    return np.array(classes)


def masses(raw, starts, parent, slot, cat):
    x = np.asarray(raw, dtype=np.float64)
    child = slot[parent]
    first = starts[np.flatnonzero(np.r_[True, np.diff(slot) != 0])]
    peak = np.maximum.reduceat(x, first, axis=1)
    shifted = np.exp(x - peak[:, child])
    total = np.add.reduceat(shifted, first, axis=1)
    y = (shifted / total[:, child]).mean(0)
    p = np.add.reduceat(y, starts)
    r = np.maximum.reduceat(y, starts)
    d = np.bincount(cat, weights=p)[cat]
    if (
        not np.isfinite(y).all()
        or np.min(p) <= 0
        or not np.allclose(np.bincount(slot, weights=p), 1)
        or np.any(d > 1 + 1e-8)
    ):
        raise ValueError("Invalid slot distribution")
    return y, p, r, d


def rewards(p, r, d, allowed, product):
    score = (p + d) / 2
    return {
        "product": product,
        "mixture": np.log(p),
        "detail": p,
        "count": score,
        "restricted": score - 1000 * (~allowed),
        "typed": (r + d) / 2,
    }


class Menu:
    def __init__(self, m):
        keys = list(map(tuple, m["keys"]))
        vocab = [
            [tuple(map(tuple, v)) if len(k) == 2 else tuple(v) for v in s]
            for k, s in zip(keys, m["vocab"], strict=True)
        ]
        self.decoder = dec.Decoder(keys, vocab)
        self.checker = dec.Search(keys, vocab)
        self.cat = categories(keys, vocab)
        self.bank = m["bank"]
        counts = np.array([max(1, len(q)) for q in self.bank])
        self.starts = np.cumsum(counts) - counts
        self.parent = np.asarray(m["parent"])
        if (
            len(keys) != 277
            or len(self.bank) != 3050
            or not np.array_equal(
                self.parent, np.repeat(np.arange(len(counts)), counts)
            )
        ):
            raise ValueError("Unexpected vocabulary")

    def generate(self, i, items, sig, scores):
        original = vote.plans(items, sig)
        decoder = self.decoder
        logits = np.stack([scores[k][0][i - 1] for k in vote.MODELS])
        product = np.stack([scores[k][1][i - 1] for k in vote.MODELS]).mean(
            0, dtype=np.float64
        )
        allowed = np.zeros(len(self.bank), dtype=bool)
        for v in original.values():
            allowed[decoder.offsets[:-1] + np.asarray(v["picks"])] = True
        y, p, r, d = masses(logits, self.starts, self.parent, decoder.groups, self.cat)
        all_scores = rewards(p, r, d, allowed, product)
        plans = {}
        outside = {}
        for k in ARMS:
            z = all_scores[k]
            v = dec.attach(decoder, decoder.decode(z)["joint"], self.bank, y)
            dec.check(self.checker, self.bank, v, y, z)
            if "actions" in v:
                ix = decoder.offsets[:-1] + np.asarray(v["picks"])
                outside[k] = int((~allowed[ix]).sum())
                if k == "restricted" and outside[k]:
                    raise ValueError("Outside local union")
                if k == "count" and "actions" in plans["detail"]:
                    other = decoder.offsets[:-1] + np.asarray(plans["detail"]["picks"])
                    if z[ix].sum() + 1e-5 < z[other].sum():
                        raise ValueError("Suboptimal utility")
            else:
                outside[k] = 0
            plans[k] = v
        return {"plans": plans, "outside": outside}


@torch.no_grad()
def run(features, data, serial, plain, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    params = features, data, serial, plain, tower, cells
    loaded = []
    ids = {}
    for module in (prior, boundary):
        cfg = read(root / module.STUDY / "protocol.json")
        if cfg["code"] != digest(Path(module.__file__)):
            raise ValueError("Different decoder")
        ids[module.STUDY] = cfg["fit"]
        loaded.append(module.load_bank(root, *params, cfg["fit"]))
    (ma, a, pa), (mb, b, pb) = loaded
    if ma != mb or pa != pb or not np.array_equal(a["height"][1], b["height"][1]):
        raise ValueError("Different images or vocabularies")
    if any(read(root / k / "protocol.json")["paired"] != pa for k in vote.ARCHIVES):
        raise ValueError("Archive pairing")
    menu = Menu(ma)
    scores = {**a, **b}
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "paired": pa,
        "archives": vote.ARCHIVES,
        "fit": ids,
        "modules": [
            digest(Path(m.__file__)) for m in (vote, prior, boundary, store, dec)
        ],
        "helpers": signature(
            (
                "decode_boundary_bundles",
                "propose_bundle_graphs",
                "plan_typed_links",
                "boundary_bundles",
                "read_bundle_roles",
            )
        ),
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: menu.generate(i, items, sig, scores),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "root", "tower", "cells"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
