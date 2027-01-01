"""Discount repeated presence predictions without tying the slots during decoding."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest
from seam_fragments import signature

from experiments.structure import band_degree_totals as previous

base = previous.base
dec = previous.dec
store = previous.store
FIT = previous.FIT
CONTROL = previous.CONTROL
SPEC = Path("docs/repeated-presence.md")
STUDY = "repeated_presence"
ARMS = ("whole", "presence", "permuted")


def kind(key):
    if len(key) == 1:
        return 0
    return 1 if key[0] == key[1] else 2


def group_slots(active, keys):
    groups = defaultdict(list)
    for j, col in enumerate(active.T):
        sig = np.packbits(col).tobytes() if 0 < col.sum() < len(col) else j
        groups[sig].append(j)
    groups = list(groups.values())
    weight = np.ones(len(keys))
    for members in groups:
        weight[members] = 1 / len(members)
    perm = weight.copy()
    rng = np.random.default_rng(1450)
    kinds = np.array([kind(k) for k in keys])
    for j in range(3):
        mask = kinds == j
        perm[mask] = rng.permutation(weight[mask])
    return groups, weight, perm


def rescore(search, z, weight, perm):
    odds = np.stack(
        [
            np.logaddexp.reduce(z[:, i + 1 : j], axis=1) - z[:, i]
            for i, j in zip(search.offsets[:-1], search.offsets[1:], strict=True)
        ],
        axis=1,
    )
    if not np.isfinite(odds).all():
        raise ValueError("Missing nonempty option")
    presence = z.copy()
    presence[:, search.offsets[:-1]] += (1 - weight) * odds
    return odds, {
        "whole": z * weight[search.groups],
        "permuted": z * perm[search.groups],
        "presence": presence,
    }


def decode(search, bank, raw, z, baseline):
    costs, broad = search.costs(z)
    old = search.offsets[:-1] + np.asarray(baseline["picks"])
    if costs[old].sum() == 0:
        selected = old
    else:
        selected, err = search.next_plan(costs, np.empty((0, len(z))), 0.0)
        if err:
            return {"failure": err}
        if costs[selected].sum() > costs[old].sum() + 1e-5:
            raise ValueError("Worse than feasible baseline")
    v = search.unpack(selected, costs, broad)
    v["regret"] = v.pop("fine")
    v["mismatch"] = 0
    result = dec.attach(search, v, bank, raw)
    dec.check(search, bank, result, raw, z)
    return result


@torch.no_grad()
def run(features, data, serial, plain, paired, root, tower, cells, full, published):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store.old.private(root)
    m, scores, h = base.load_bank(
        root, features, data, serial, plain, tower, cells, FIT
    )
    cfg = {"paired": h}
    keys, vocab, y, _ = base.fit.reg.train_rows(data, paired, cfg, 10000)
    if [list(k) for k in keys] != m["keys"] or list(map(len, vocab)) != list(
        map(len, m["vocab"])
    ):
        raise ValueError("Training vocabulary changed")
    search = dec.Search(keys, vocab)
    raw, z = scores["height"]
    z = z.astype(float)
    active = y.numpy() != search.offsets[:-1]
    groups, w, perm = group_slots(active, keys)
    odds, variants = rescore(search, z, w, perm)
    print(
        "slots",
        len(keys),
        "groups",
        len(groups),
        "repeated",
        sum(len(g) > 1 for g in groups),
        flush=True,
    )
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": FIT,
        "paired": h,
        "keys": [list(k) for k in keys],
        "groups": groups,
        "weights": w.tolist(),
        "permutation": perm.tolist(),
        "archives": {base.STUDY: CONTROL},
        "modules": [digest(Path(v.__file__)) for v in (base, store, dec, base.fit)],
        "helpers": signature(
            (
                "propose_bundle_graphs",
                "decode_boundary_bundles",
                "boundary_bundles",
                "train_typed_links",
                "plan_typed_links",
            )
        ),
    }

    def process(i, items, sig):
        old = items[0]["plans"]["height"]
        j = i - 1
        dec.check(search, m["bank"], old, raw[j], z[j])
        return {
            "odds": odds[j].tolist(),
            "plans": {
                k: decode(search, m["bank"], raw[j], variants[k][j], old) for k in ARMS
            },
        }

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in base.fit.ARGS:
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
