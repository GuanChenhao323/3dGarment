"""Predict numerical vectors by exact agreement among image neighbors before grading."""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from boundary_bundles import compile_actions, encode
from predict_stitch_program import digest, read
from read_bundle_roles import named_keys
from seam_fragments import signature

from experiments.structure import receiver_cover as training
from sewable.gen.train import target_of

old = training.old
store = old.store
fit = old.pred.prior.base.fit
STUDY = "receiver_joint_choice"
SPEC = Path("docs/receiver-joint-choice.md")
DICTIONARY = "a964d12ee189e17ce0519034f33ab4ba7a866b5163a02de41183aa9340105ae7"
ARMS = ("global", "separate", "joint", "shift")


def optimize(hits, counts):
    n = hits[0].shape[1]
    if not 1 <= n <= 32:
        raise ValueError("Invalid neighborhood")
    weights = np.arange(n, 0, -1)

    def value(bits):
        return sum(n - j for j in range(n) if bits & (1 << j))

    states = {(1 << n) - 1: (0, 0, ())}
    ind = []
    common = (1 << n) - 1
    for table, total in zip(hits, counts, strict=True):
        if table.shape != (len(total), n):
            raise ValueError("Unaligned hits")
        scores = table @ weights
        masks = [sum(1 << j for j, b in enumerate(v) if b) for v in table]
        best = max(range(len(total)), key=lambda j: (scores[j], total[j], -j))
        ind.append(best)
        common &= masks[best]
        nxt = {}
        for key, (v, f, seq) in states.items():
            for j, b in enumerate(masks):
                new = key & b
                trial = (v + int(scores[j]), f + int(total[j]), seq + (-j,))
                if new not in nxt or trial > nxt[new]:
                    nxt[new] = trial
        states = nxt
    score, _, _, choice = max((value(k), *v) for k, v in states.items())
    joint = [-j for j in choice]
    if score < value(common) or (score == value(common) and ind != joint):
        raise ValueError("Tie policy drift")
    return ind, joint, value(common), score


def index(s, m, menus, data, paired):
    source = paired / "program.train.jsonl"
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        seq = z["steps"][:, 0]
        offsets = z["offsets"]
    labels = np.load(data / "program.npy", allow_pickle=False)
    ids = {
        (k, v): int(a + i)
        for k, opts, a in zip(s.keys, s.vocab, s.offsets[:-1], strict=True)
        for i, v in enumerate(opts)
    }
    grouped = defaultdict(list)
    for t, ((a, b), item) in enumerate(
        zip(pairwise(offsets), records(source), strict=True)
    ):
        obj = json.loads(target_of(item))
        h = encode(obj)
        if item["split"] != "train" or compile_actions(h) != seq[a:b].tolist():
            raise ValueError("Swapped row")
        for k, c, v, L in old.lengths(obj, h, labels[a:b]):
            grouped[ids[k, h[k]], c].append((t, v, L))
    table = {}
    for idx, entries in enumerate(m["bank"]):
        for j, (label, center, n) in enumerate(entries):
            rows = grouped.pop((idx, tuple(label)))
            if len(rows) != n:
                raise ValueError("Occurrence mismatch")
            r, v, L = zip(*rows, strict=True)
            if len(set(r)) != n or np.median(v, axis=0).tolist() != center:
                raise ValueError("Training drift")
            if len(menus[idx][j]) == 1:
                continue
            ok = old.covered(label, menus[idx][j], v, L)
            if not ok.any(axis=0).all():
                raise ValueError("Training support lost")
            table[idx, j] = (np.array(r), ok, ok.sum(axis=1))
    if grouped or t != 9999:
        raise ValueError("Incomplete inventory")
    return table


def variable(s, bank, menus, p):
    masked = {}
    keys = {}
    for k, opts, j, base in zip(
        s.keys, s.vocab, p["picks"], s.offsets[:-1], strict=True
    ):
        if j:
            masked[k] = opts[j]
            keys[k] = int(base + j)
    tags = named_keys([k for k in masked if len(k) == 1], masked, p["stitches"])
    pieces = defaultdict(dict)
    for h, (x, y, w, i, j) in enumerate(tags):
        t = next(t for t, e in enumerate(w) if e[:2] == (i, j))
        pieces[x, y][t] = h
    result = {}
    for k, d in pieces.items():
        idx = keys[k]
        pos = [d[t] for t in range(len(d))]
        actual = [p["operations"][j] for j in pos]
        valid = [
            (t, c)
            for t, (c, v, _) in enumerate(bank[idx])
            if old.commands(c, v) == actual
        ]
        if len(valid) != 1:
            raise ValueError("Unidentified emitted label")
        t, c = valid[0]
        if len(menus[idx][t]) > 1:
            result[idx, t] = (pos, [old.commands(c, z) for z in menus[idx][t]])
    return result


def select(lookup, local, similarity):
    if not local:
        return {k: [] for k in ARMS}, 0, [], 0
    tables = [lookup[k] for k in local]
    counts = [t[2] for t in tables]
    global_ids = [int(x.argmax()) for x in counts]
    shared = tables[0][0]
    for rows, _, _ in tables[1:]:
        shared = np.intersect1d(shared, rows, assume_unique=True)
    if not len(shared):
        return dict.fromkeys(ARMS, global_ids), 0, [], 0

    def choose(scores):
        near = shared[np.argsort(-scores[shared], kind="stable")[:32]]
        hits = []
        for rows, ok, _ in tables:
            j = np.searchsorted(rows, near)
            if not np.array_equal(rows[j], near):
                raise ValueError("Wrong neighborhood")
            hits.append(ok[:, j])
        return optimize(hits, counts), near.tolist()

    (separate, joint, a, b), near = choose(similarity[0])
    (_, shift, _, _), control = choose(similarity[1])
    return (
        dict(zip(ARMS, (global_ids, separate, joint, shift), strict=True)),
        len(shared),
        [near, control],
        b - a,
    )


def emit(local, selection, p):
    operations = list(p["operations"])
    for (pos, options), j in zip(local.values(), selection, strict=True):
        for h, op in zip(pos, options[j], strict=True):
            operations[h] = op
    return operations


def predict(s, bank, menus, lookup, p, similarity):
    local = variable(s, bank, menus, p)
    z, n, ids, delta = select(lookup, local, similarity)
    return {
        "operations": {k: emit(local, x, p) for k, x in z.items()},
        "picks": z,
        "count": len(local),
        "shared": n,
        "train_indices": ids,
        "gain": delta,
    }


def visual(root, features, tower, cells, pair):
    if fit.stamp(root, features, tower, cells, {"paired": pair}) != read(
        root / fit.STUDY / "protocol.json"
    ):
        raise ValueError("Changed image sources")
    train, state = fit.reg.visual(features, tower, cells, "train", 10000)
    for k, x in state.items():
        if not np.array_equal(
            np.load(root / "regional_fit/all" / (k + ".npy"), allow_pickle=False), x
        ):
            raise ValueError("Different standardization")
    val, _ = fit.reg.visual(features, tower, cells, "val", 500, state)

    def norm(x):
        length = x.norm(dim=1, keepdim=True)
        if torch.any(length == 0):
            raise ValueError("No evidence")
        return x / length

    return (norm(val) @ norm(train).T).numpy()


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
    sim = visual(root, features, tower, cells, cfg["paired"])
    lookup = index(s, m, menus, data, paired)
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "archives": {old.pred.prior.base.STUDY: old.pred.prior.CONTROL},
        "paired": cfg["paired"],
        "bank": old.BANK,
        "dictionary": DICTIONARY,
        "data": cfg["data"],
        "features": digest(root / fit.STUDY / "protocol.json"),
        "modules": [digest(Path(v.__file__)) for v in (old, store, training, fit)],
        "helpers": signature(
            (
                "read_bundle_roles",
                "boundary_bundles",
                "probe_mate_length",
                "prepare_anonymous",
                "train_regional_programs",
                "fit_stitch_address_table",
            )
        ),
    }

    def process(i, items, sig):
        p = items[0]["plans"]["height"]
        return predict(
            s, m["bank"], menus, lookup, p, (sim[i - 1], sim[(i - 1 + 250) % 500])
        )

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "paired", "root", "tower", "cells"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
