"""Cross the name and position factors of a generated bundle address."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read

from experiments.structure import contact_shortlist as parent

SPEC = Path("docs/address-factors.md")
STUDY = "address_factors"
SOURCES = ("global", "names", "position", "address")
old = parent.old
BUDGETS = old.BUDGETS
ordered = old.ordered
store = old.store
layout = old.layout
w = old.w
PREVIOUS = "c2e1b8cfec04a85855d7079c82b17ab2b38e5c3469b0200e56973981c2d5914a"


def factors(full, keys):
    reverse = {i: val for val, i in keys.items()}
    books = {}
    groups = defaultdict(lambda: defaultdict(set))
    for (c, i), book in full.items():
        if i is None:
            books[c, None] = book
        if not isinstance(i, int):
            continue
        books[c, i] = book
        name, pos = reverse[i]
        for k in (("name", name), ("pos", pos)):
            values = groups[c, k]
            for t, v in book[1].items():
                values[t].update(v)
    for k, d in groups.items():
        books[k] = (np.array(sorted(d)), {t: sorted(v) for t, v in d.items()})
    return books, keys


def choices_for(books, code, k, v, addr, sim, cache):
    def get(key):
        if (code, key) not in cache:
            cache[code, key] = old.top(books[code, key], sim)
        return cache[code, key]

    glob = get(None)
    if len(glob) == 1:
        return [glob] * 4
    return [glob] + [
        parent.fill(get(key), glob) for key in (("name", k), ("pos", v), addr)
    ]


def grade(items, sig, ref, sim, lookup, bank, search):
    h, q, d, c, g, history = items
    if any(history["input"][k] != v for k, v in sig.items() if k != parent.STUDY):
        raise ValueError("Changed input")
    books, keys = lookup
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
            k = addr[idx]
            choices = choices_for(books, key, k, selected[k], idx, sim, cache)
            groups.append(
                (
                    [data[1][i][0] for i in row["slots"]],
                    list(map(w.mark, acts)),
                    choices,
                )
            )
        parts = ordered.rings(ordered.annotated(data, ops=ops), True)
        result[arm] = old.recall(parts, targets, groups)
        if any(result[arm][i] != history[arm][i] for i in (0, 3)):
            raise ValueError("Control drift")
    if any((k in result) != (k in history) for k in w.ARMS) or any(
        result[k] != history[k] for k in ("previous", "novel", "unseen", "group")
    ):
        raise ValueError("Cohort drift")
    return result


def tables(rows):
    scores = []
    pairs = []
    interactions = []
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
        for i, j in ((1, 0), (2, 0), (3, 0), (3, 1), (3, 2), (1, 2), (None, None)):
            delta = (
                a[:, i] - a[:, j]
                if i is not None
                else a[:, 3] - a[:, 2] - a[:, 1] + a[:, 0]
            )
            ci = cluster([r["group"] for r in rows], delta.tolist())
            for k, v, z in zip(BUDGETS, delta.T, ci, strict=True):
                stat = {
                    "arm": arm,
                    "budget": k,
                    **{
                        key: z[key]
                        for key in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                    },
                }
                if i is None:
                    interactions.append(stat)
                else:
                    pairs.append(
                        {
                            **stat,
                            "source": SOURCES[i],
                            "control": SOURCES[j],
                            "gain": int((v == 1).sum()),
                            "loss": int((v == -1).sum()),
                        }
                    )
    return {
        "address_factors_scores.csv": scores,
        "address_factors_pairs.csv": pairs,
        "address_factors_interactions.csv": interactions,
    }


def run(root, paired, refs, data, features, tower, cells, full, published):
    if digest(Path(old.__file__)) != read(root / old.STUDY / "protocol.json")["code"]:
        raise ValueError("Changed S485")
    if (
        digest(Path(parent.__file__))
        != read(root / parent.STUDY / "protocol.json")["code"]
    ):
        raise ValueError("Changed S486")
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
    lookup = factors(*parent.index(s, model, data, paired))
    tag = {
        "archives": {**cfg["archives"], parent.STUDY: PREVIOUS},
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "previous": digest(root / parent.STUDY / "protocol.json"),
    }

    def process(i, items, sig):
        return grade(
            items,
            sig,
            cohort[i - 1],
            visual[i - 1],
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
