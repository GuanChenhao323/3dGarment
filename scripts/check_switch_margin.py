"""Replay the learned margin menu and check every rival against the full decoder matrix."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from plan_conditional_links import private
from predict_stitch_program import digest, read
from propose_bundle_graphs import Search
from train_switch_margin import menus
from train_typed_links import ARMS, backbone, train_rows


def check(dec, batch):
    ids = np.stack(batch)
    if not np.all(dec.groups[ids] == np.arange(len(dec.keys))):
        raise ValueError("Mismatched group")
    indicator = np.zeros((len(batch), len(dec.groups)), dtype=np.float64)
    np.put_along_axis(indicator, ids, 1, axis=1)
    totals = (dec.A @ indicator.T).T
    if not np.all((dec.lo <= totals) & (totals <= dec.hi)):
        raise ValueError("Infeasible assignment")


def run(features, data, serial, plain, paired, root, first):
    torch.set_num_threads(1)
    private(root)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    n = 128 if first else 10000
    fit = root / "switch_margin_fit"
    folder = fit / ("first" if first else "all")
    receipt = read(folder / "done.json")
    meta = read(fit / "protocol.json")
    if not (
        receipt["source"] == digest(fit / "protocol.json")
        and meta["paired"] == cfg["paired"] == digest(paired / "paired.json")
        and meta["code"] == digest(Path("scripts/train_switch_margin.py"))
        and receipt["n"] == n
    ):
        raise ValueError("Inputs changed")
    keys, vocab, y, offsets = train_rows(data, paired, cfg, n)
    dec = Search(keys, vocab)
    edits = menus(x, y, offsets, dec)
    h = hashlib.sha256(json.dumps(edits, separators=(",", ":")).encode()).hexdigest()
    for arm in ARMS:
        info = receipt["fits"][arm]
        if not (
            info["menu"] == h == receipt["counts"]["menu"]
            and info["hash"] == digest(folder / (arm + ".pt"))
        ):
            raise ValueError("Different menu or classifier")
    batch = []
    count = terms = 0
    for base, choices in zip(y.numpy(), edits, strict=True):
        batch.append(base)
        for c in choices:
            row = base.copy()
            for g, v in c:
                row[g] = v
            if np.array_equal(dec.classes[base], dec.classes[row]) or int(
                np.count_nonzero(row != base)
            ) != len(c):
                raise ValueError("Spurious component")
            batch.append(row)
            count += 1
            terms += len(c)
            if len(batch) >= 256:
                check(dec, batch)
                batch = []
        if len(batch) >= 256:
            check(dec, batch)
            batch = []
    if batch:
        check(dec, batch)
    if count != receipt["counts"]["edits"] or terms != receipt["counts"]["terms"]:
        raise ValueError("Missing changes")
    print(n, count, terms, h)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
