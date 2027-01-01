"""Compare contact-matched observation lists to global and named retrieval."""

import argparse
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read

from experiments.structure import incident_shortlist as old

SPEC = Path("docs/contact-shortlist.md")
STUDY = "contact_shortlist"
SOURCES = ("global", "contact", "shift", "address")
BUDGETS = old.BUDGETS
ordered = old.ordered
store = old.store
layout = old.layout
w = old.w
PREVIOUS = "e3a45d8db480729e7bb9e3e324c42440835ca811b049f417d11ea7543b8b6fd7"


def signature(h, k):
    a, b = k
    pos = defaultdict(set)
    for i, j, _ in h[k]:
        pos[a].add(i)
        pos[b].add(j)

    def ring(p, i):
        z = tuple(2 if t in pos[p] else int(s) for t, s in enumerate(h[p,]))
        if z[i] != 2 or not h[p,][i]:
            raise ValueError("Unsewn focal edge")
        return z[i:] + z[:i]

    result = []
    for i, j, flag in h[k]:
        arms = ring(a, i), ring(b, j)
        result.append((flag % 2, *arms[:: (-1 if flag >= 2 else 1)]))
    return a == b, tuple(result)


def index(s, model, data, paired):
    keys = {
        (k, v): int(start + i)
        for k, opts, start in zip(s.keys, s.vocab, s.offsets[:-1], strict=True)
        for i, v in enumerate(opts)
    }
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        tokens = z["steps"][:, 0]
        offsets = z["offsets"]
    labels = np.load(data / "program.npy", allow_pickle=False)
    books = defaultdict(lambda: defaultdict(set))
    counts = defaultdict(list)
    base = layout.prev
    for t, ((a, b), item) in enumerate(
        zip(
            pairwise(offsets), base.records(paired / "program.train.jsonl"), strict=True
        )
    ):
        obj = json.loads(base.target_of(item))
        h = base.encode(obj)
        if item["split"] != "train" or base.compile_actions(h) != tokens[a:b].tolist():
            raise ValueError("Training order drift")
        for key, c, v, _ in base.old.lengths(obj, h, labels[a:b]):
            addr = keys[key, h[key]]
            counts[addr, c].append(v)
            x = w.measure.physical(c, v)
            for tag in (None, signature(h, key), addr):
                books[c, tag][t].add(x)
    for i, block in enumerate(model["bank"]):
        for code, center, n in block:
            arr = counts.pop((i, tuple(code)))
            if len(arr) != n or np.median(arr, axis=0).tolist() != center:
                raise ValueError("Different labels")
    if counts or t != 9999:
        raise ValueError("Unexpected inventory")
    return {
        k: (np.array(sorted(d)), {t: sorted(v) for t, v in d.items()})
        for k, d in books.items()
    }, keys


def fill(local, global_list):
    rows = dict.fromkeys(
        tuple(v) for candidates in (local, global_list) for v in candidates
    )
    if len(global_list) < max(BUDGETS) and len(rows) != len(global_list):
        raise ValueError("Out of pool")
    return np.array(list(rows)[: len(global_list)])


def lists(books, code, tag, addr, sims, cache):
    def get(k, j):
        key = (code, k, j)
        if key not in cache:
            cache[key] = old.top(books[code, k], sims[j]) if (code, k) in books else []
        return cache[key]

    glob = get(None, 0)
    if not len(glob):
        raise ValueError("Missing code")
    if len(glob) == 1:
        return [glob] * 4
    rows = [
        glob,
        fill(get(tag, 0), glob),
        fill(get(tag, 1), get(None, 1)),
        fill(get(addr, 0), glob),
    ]
    if len(set(map(len, rows))) != 1:
        raise ValueError("Budget mismatch")
    return rows


def grade(items, sig, ref, sims, lookup, bank, search):
    h, q, d, c, g, history = items
    if any(history["input"][k] != v for k, v in sig.items() if k != old.STUDY):
        raise ValueError("Prior input drift")
    books, keys = lookup
    if (
        any(
            v["rank"] != h["rank"] or v["input"]["height_draw"] != sig["height_draw"]
            for v in items[1:]
        )
        or g["input"][w.draw.STUDY] != sig[w.draw.STUDY]
        or c["input"]["incident_transfer"] != sig["incident_transfer"]
    ):
        raise ValueError("Input drift")
    p = h["plans"]["height"]
    data = ordered.named(p)
    selected = {
        k: opts[j]
        for k, opts, j in zip(search.keys, search.vocab, p["picks"], strict=True)
        if j
    }
    addr = {keys[k, v]: k for k, v in selected.items() if len(k) == 2}
    if layout.prev.compile_actions(selected) != p["actions"]:
        raise ValueError("Different operands")
    result = {k: g[k] for k in ("group", "unseen", "novel")}
    result["previous"] = g["scores"]["height_median"]["side"]
    target = ordered.annotated(
        ordered.structure(json.loads(ref["geometry_text"])),
        truth=ordered.expected(*ordered.reference(ref)),
    )
    targets = ordered.rings(target, True)
    cache = {}
    for arm in w.ARMS:
        if not g["scores"][arm + "_median"]["side"]:
            continue
        ops = c["commands"][arm + "_median"]
        groups = []
        for row, j in zip(q["rows"], d["choices"][arm], strict=True):
            code, center, _ = bank[row["idx"]][j]
            key = tuple(code)
            acts = [ops[i] for i in row["slots"]]
            if acts != layout.prev.old.commands(code, center):
                raise ValueError("Different code")
            idx = row["idx"]
            tag = signature(selected, addr[idx])
            choices = lists(books, key, tag, idx, sims, cache)
            groups.append(
                (
                    [data[1][i][0] for i in row["slots"]],
                    list(map(w.mark, acts)),
                    choices,
                )
            )
        parts = ordered.rings(ordered.annotated(data, ops=ops), True)
        result[arm] = old.recall(parts, targets, groups)
        if result[arm][0] != history[arm][0]:
            raise ValueError("Global drift")
    if any((k in result) != (k in history) for k in w.ARMS) or any(
        result[k] != history[k] for k in ("previous", "novel", "unseen", "group")
    ):
        raise ValueError("Cohort drift")
    return result


def tables(rows):
    scores = []
    pairs = []
    for arm in w.ARMS:
        active = np.array([arm in r for r in rows])
        a = np.array([r.get(arm, np.zeros((4, 3), int)) for r in rows])
        if np.any(np.diff(a, axis=2) < 0):
            raise ValueError("Invalid prefix counts")
        for group, n in (
            ("all", 500),
            ("unseen", 111),
            ("novel", 42),
            ("new", 14 if arm == "pair" else 17),
        ):
            mask = np.array(
                [
                    group == "all"
                    or (
                        bool(r.get(group))
                        if group != "new"
                        else arm in r and not r["previous"]
                    )
                    for r in rows
                ]
            )
            if mask.sum() != n:
                raise ValueError("Cohort drift")
            for source, v in zip(SOURCES, a[mask].sum(0), strict=True):
                scores.append(
                    {
                        "arm": arm,
                        "group": group,
                        "source": source,
                        "n": n,
                        "directed": int(active[mask].sum()),
                        **{
                            "k" + str(k): int(x)
                            for k, x in zip(BUDGETS, v, strict=True)
                        },
                    }
                )
        for i, j in ((1, 0), (2, 0), (3, 0), (1, 2)):
            delta = a[:, i] - a[:, j]
            ci = cluster([r["group"] for r in rows], delta.tolist())
            for k, v, z in zip(BUDGETS, delta.T, ci, strict=True):
                pairs.append(
                    {
                        "arm": arm,
                        "source": SOURCES[i],
                        "control": SOURCES[j],
                        "budget": k,
                        "gain": int((v == 1).sum()),
                        "loss": int((v == -1).sum()),
                        **{
                            key: z[key]
                            for key in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                    }
                )
    return {
        "contact_shortlist_scores.csv": scores,
        "contact_shortlist_pairs.csv": pairs,
    }


def run(root, paired, refs, data, features, tower, cells, full, published):
    if digest(Path(old.__file__)) != read(root / old.STUDY / "protocol.json")["code"]:
        raise ValueError("Changed S485")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    cfg = read(root / w.STUDY / "protocol.json")
    inputs = read(root / layout.prev.STUDY / "protocol.json")
    path = root / "regional_fit/all/done.json"
    if not (
        cfg["code"] == digest(Path(w.__file__))
        and cfg["paired"] == digest(paired / "paired.json")
        and cfg["refs"] == digest(refs)
        and inputs["data"] == digest(data / "protocol.json")
        and inputs["code"] == digest(Path(layout.prev.__file__))
        and inputs["fit"] == layout.prev.vocabulary.pred.pred.FIT
        and digest(path) == w.measure.base.pred.pred.base.fit.FIT
        and all(
            digest(data / x) == read(data / "protocol.json")["files"][x]
            for x in ("shapes.npz", "program.npy")
        )
    ):
        raise ValueError("Changed inputs")
    cohort = ordered.cohort(paired, refs)
    visual = layout.prev.previous.visual(root, features, tower, cells, cfg["paired"])
    model = read(path)
    s = layout.prev.old.pred.decoder(model)
    lookup = index(s, model, data, paired)
    tag = {
        "archives": {**cfg["archives"], old.STUDY: PREVIOUS},
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "previous": digest(root / old.STUDY / "protocol.json"),
    }

    def process(i, items, sig):
        j = (i - 1 + 250) % 500
        return grade(
            items,
            sig,
            cohort[i - 1],
            (visual[i - 1], visual[j]),
            lookup,
            model["bank"],
            s,
        )

    if full:
        store.old.base.check(root / STUDY, "first")
    store.stage(root, STUDY, tag, full, published, process, tables)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired", "refs", "data", "features", "tower", "cells"):
        cli.add_argument(k, type=Path)
    for k in ("full", "published"):
        cli.add_argument("--" + k, action="store_true")
    run(**vars(cli.parse_args()))
