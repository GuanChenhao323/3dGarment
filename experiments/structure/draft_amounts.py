"""Choose training vectors on a fixed relabeling without access to evaluation references."""

import argparse
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read
from seam_fragments import signature

from experiments.structure import predict_draft_roles as role
from experiments.structure import receiver_joint_choice as reader

store = role.store
fit = role.fit
old = reader.old
training = reader.training
DICTIONARY = reader.DICTIONARY
SPEC = Path("docs/draft-amounts.md")
STUDY = "draft_amounts"
ARCHIVES = {
    **role.archive.INPUTS,
    role.STUDY: "06282ec95bef931a8baa18896867cc4443b24201cbb8930502b73f5e3be10a77",
}
METHODS = (*fit.ARMS, "ratio", "separate")
SCOPES = ("local", "context")
ARMS = tuple(p + "_" + k for p in SCOPES for k in METHODS)


def identify(bank, idx, ops):
    found = [t for t, (c, v, _) in enumerate(bank[idx]) if old.commands(c, v) == ops]
    if len(found) != 1:
        raise ValueError("Unidentified median")
    return found[0]


def nearest(codes, menu, arc, amounts):
    c = np.asarray(codes)
    take = np.flatnonzero(c)
    if not len(take):
        return 0
    donor = (c[take] - 1) % 2
    recv = arc[take, 1 - donor]
    if amounts is None:
        target = np.divide(arc[take, donor], np.maximum(1e-8, recv))
        target = np.where(
            c[take] <= 2,
            target.clip(1, 1.5),
            np.where(c[take] <= 4, 1.1, target.clip(1.1, 3.0)),
        )
    else:
        target = np.exp(amounts[take, c[take]].astype(float))
    scores = (np.abs(old.values(codes, menu)[:, take] / target - 1) * recv).max(axis=1)
    if not np.isfinite(scores).all():
        raise ValueError("Invalid score")
    return int(scores.argmin())


def predict(s, bank, menus, lookup, similarity, nets, items, sig):
    h, d, v = items
    plan, entry = role.archive.source([h, d], sig)
    if (
        v["input"] != {k: sig[k] for k in role.archive.INPUTS}
        or v["commands"]["height"] != plan["operations"]
    ):
        raise ValueError("Generation drift")
    p = {**plan, "operations": v["commands"]["fused_graph"]}
    changed = []
    for idx, pos in role.positions(s, plan).items():
        a, b = [
            identify(bank, idx, [m["operations"][t] for t in pos]) for m in (plan, p)
        ]
        if a != b:
            changed.append(idx)
    if bool(changed) != (p["operations"] != plan["operations"]):
        raise ValueError("Label drift")
    if not changed:
        return {"changed": [], "count": 0, "picks": {}}
    local = reader.variable(s, bank, menus, p)
    x, adj, arc = role.src.drawing(entry["drawing"]["geometry"])
    amounts = {}
    for k, (net, mean, std) in nets.items():
        features = torch.from_numpy(((x - mean) / std).clip(-5.0, 5.0))
        z, r = net(features, torch.from_numpy(adj))
        if role.direct(z, r) != v["commands"][k]:
            raise ValueError("Changed reader")
        amounts[k] = r.numpy()
    choices, n, _, _ = reader.select(lookup, local, similarity)
    picks = {k: [] for k in ARMS}
    for j, ((idx, t), (pos, opts)) in enumerate(local.items()):
        codes = bank[idx][t][0]
        for k in METHODS:
            u = (
                choices["separate"][j]
                if k == "separate"
                else nearest(
                    codes,
                    menus[idx][t],
                    arc[pos],
                    None if k == "ratio" else amounts[k][pos],
                )
            )
            if not 0 <= u < len(opts):
                raise ValueError("Invalid vector")
            picks["context_" + k].append(u)
            picks["local_" + k].append(u if idx in changed else 0)
    return {
        "changed": changed,
        "count": len(local),
        "shared": n,
        "picks": picks,
        "commands": {k: reader.emit(local, sel, p) for k, sel in picks.items()},
    }


@torch.no_grad()
def run(features, data, paired, root, tower, cells, full, published):
    store.old.private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    path = root / "regional_fit/all/done.json"
    file = root / training.STUDY / "dictionary.json"
    cfg = read(root / old.STUDY / "protocol.json")
    if not (
        digest(path) == old.BANK
        and digest(file) == DICTIONARY
        and digest(data / "protocol.json") == cfg["data"]
        and old.config(paired) == cfg["training"]
        and digest(Path(old.__file__)) == cfg["code"]
    ):
        raise ValueError("Input drift")
    if any(
        digest(data / x) != read(data / "protocol.json")["files"][x]
        for x in ("shapes.npz", "program.npy")
    ):
        raise ValueError("Changed training labels")
    m = read(path)
    menus = read(file)["books"]["minimax"]
    s = old.pred.decoder(m)
    sim = reader.visual(root, features, tower, cells, cfg["paired"])
    lookup = reader.index(s, m, menus, data, paired)

    folder = root / fit.STUDY / "all"
    receipt = read(folder / "done.json")
    history = read(root / role.STUDY / "protocol.json")
    if (
        digest(folder / "done.json") != role.TRAIN
        or history["paired"] != cfg["paired"]
        or history["code"] != digest(Path(role.__file__))
        or digest(Path(fit.__file__)) != read(folder / "protocol.json")["code"]
    ):
        raise ValueError("Reader drift")
    nets = {k: fit.restore(folder, k, receipt) for k in fit.ARMS}
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": ARCHIVES,
        "fit": role.TRAIN,
        "paired": cfg["paired"],
        "data": cfg["data"],
        "dictionary": DICTIONARY,
        "bank": old.BANK,
        "features": digest(root / reader.fit.STUDY / "protocol.json"),
        "modules": [
            digest(Path(mod.__file__))
            for mod in (reader, role, fit, old, training, role.src, role.archive, store)
        ],
        "helpers": signature(
            (
                "read_bundle_roles",
                "boundary_bundles",
                "probe_mate_length",
                "prepare_anonymous",
                "train_regional_programs",
                "fit_stitch_address_table",
                "train_reachable_vertex",
                "anonymous_pattern",
            )
        ),
    }

    def process(i, items, sig):
        return predict(
            s,
            m["bank"],
            menus,
            lookup,
            (sim[i - 1], sim[(i - 1 + 250) % 500]),
            nets,
            items,
            sig,
        )

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "paired", "root", "tower", "cells"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
