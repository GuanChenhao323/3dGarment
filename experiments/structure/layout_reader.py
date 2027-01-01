"""Use the entire predicted layout to choose a legal bundle instruction."""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from predict_stitch_program import digest, read

from experiments.structure import bundle_success as prev

STUDY = "layout_reader"
SPEC = Path("docs/layout-reader.md")
ARMS = ("label", "amount", "both", "permuted")
PARENT = "aeb8923e5aaaaf283f2d45e2efe40a960d70d60d2058998378a6c3ffe2e909d9"
HEIGHT = prev.base.STUDY
store = prev.store


def build(s, m, data, paired):
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        seq = z["steps"][:, 0]
        offsets = z["offsets"]
    labels = np.load(data / "program.npy", allow_pickle=False)
    table = {
        (k, v): int(start + j)
        for k, opts, start in zip(s.keys, s.vocab, s.offsets[:-1], strict=True)
        for j, v in enumerate(opts)
    }
    codes = {
        (idx, tuple(c)): j
        for idx, block in enumerate(m["bank"])
        for j, (c, _, _) in enumerate(block)
    }
    members = defaultdict(list)
    pools = defaultdict(list)
    medians = defaultdict(set)
    layouts = np.zeros((10000, len(s.ind)), dtype=bool)
    for t, ((a, b), item) in enumerate(
        zip(
            pairwise(offsets), prev.records(paired / "program.train.jsonl"), strict=True
        )
    ):
        obj = json.loads(prev.target_of(item))
        h = prev.encode(obj)
        if item["split"] != "train" or prev.compile_actions(h) != seq[a:b].tolist():
            raise ValueError("Different training order")
        layouts[t, [table[k, v] for k, v in h.items()]] = True
        for k, c, v, lengths in prev.old.lengths(obj, h, labels[a:b]):
            idx = table[k, h[k]]
            members[idx].append((t, codes[idx, c]))
            pools[c].append((t, v, lengths))
    for idx, block in enumerate(m["bank"]):
        if not block or idx not in members:
            continue
        vals = np.array(members[idx])
        ids = vals[:, 0]
        y = vals[:, 1]
        counts = np.bincount(y, minlength=len(block))
        if not np.array_equal(
            ids, np.flatnonzero(layouts[:, idx])
        ) or counts.tolist() != [r[2] for r in block]:
            raise ValueError("Label population changed")
        members[idx] = (ids, y, counts / len(ids))
        for c, center, _ in block:
            medians[tuple(c)].add(tuple(center))
    books = {c: prev.Book(c, rows, medians[c]) for c, rows in pools.items()}
    if (
        t != 9999
        or len(books) != 41
        or sum(len(v[2]) for v in members.values()) != 3207
    ):
        raise ValueError("Training coverage changed")
    return layouts, layouts.sum(1), members, books


def similarity(layouts, total, selected):
    if not len(selected):
        raise ValueError("Empty query")
    common = layouts[:, selected].sum(1)
    return common / (total + len(selected) - common)


def multipliers(group, sim):
    ids, y, p = group
    sel = np.argsort(-sim[ids], kind="stable")[:32]
    c = np.bincount(y[sel], minlength=len(p))
    return np.sqrt((c + 8 * p) / ((len(sel) + 8) * p))


def choose(bank, rows, member, books, sim, n):
    cache = {}
    commands = {a: [None] * n for a in ARMS}
    trace = []
    for r in rows:
        idx = r["idx"]
        entries = bank[idx]
        prob = np.array(r["probs"])
        factors = (
            [multipliers(member[idx], v) for v in sim]
            if len(entries) > 1
            else [np.ones(1)] * 2
        )
        votes = []
        for j, (code, center, _) in enumerate(entries):
            c = tuple(code)
            opts = [r["votes"][j][1]]
            for t in range(2):
                if (t, c) not in cache:
                    cache[t, c] = books[c].winners(sim[t])
                opts.append(books[c].resolve(center, cache[t, c]))
            votes.append(opts)
        picks = []
        for a, bias, col in zip(
            ARMS, (factors[0], 1.0, factors[0], factors[1]), (0, 1, 1, 2), strict=True
        ):
            j = int(np.argmax(prob * bias * np.array([v[col][0] for v in votes])))
            picks.append(j)
            cmd = prev.old.commands(entries[j][0], votes[j][col][1])
            for i, v in zip(r["slots"], cmd, strict=True):
                commands[a][i] = v
        trace.append([idx, picks])
    if any(None in ops for ops in commands.values()):
        raise ValueError("Incomplete plan")
    return {"commands": commands, "labels": trace}


def run(root, paired, data, full, published):
    torch.set_num_threads(1)
    cfg = read(root / prev.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    if not (
        cfg["code"] == digest(Path(prev.__file__))
        and read(root / prev.old.STUDY / "protocol.json")["training"]
        == prev.old.config(paired)
        and cfg["paired"] == digest(paired / "paired.json")
        and digest(path) == prev.old.BANK
        and cfg["data"] == digest(data / "protocol.json")
        and all(
            digest(data / x) == read(data / "protocol.json")["files"][x]
            for x in ("shapes.npz", "program.npy")
        )
    ):
        raise ValueError("Different S461 input")
    m = read(path)
    s = prev.old.pred.decoder(m)
    layouts, total, member, books = build(s, m, data, paired)
    permutation = np.random.default_rng(1478).permutation(len(total))
    tag = {
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "parent": digest(root / prev.STUDY / "protocol.json"),
        "paired": cfg["paired"],
        "archives": {prev.STUDY: PARENT, HEIGHT: cfg["archives"][HEIGHT]},
    }

    def process(i, items, sig):
        q, h = items
        if q["input"][HEIGHT] != sig[HEIGHT]:
            raise ValueError("Different layout")
        p = h["plans"]["height"]
        prev.reconstruct(s, m["bank"], p, q["rows"])
        x = np.asarray(p["picks"])
        sim = similarity(layouts, total, (s.offsets[:-1] + x)[x > 0])
        return choose(
            m["bank"],
            q["rows"],
            member,
            books,
            [sim, sim[permutation]],
            len(p["operations"]),
        )

    store.stage(root, STUDY, tag, full, published, process)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "data"):
        p.add_argument(k, type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
