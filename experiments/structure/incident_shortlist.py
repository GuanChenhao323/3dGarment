"""Measure shared-code shortlist recall with matched and shifted queries."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from audit_seam_menus import maps
from cluster_plan_rules import cluster
from predict_stitch_program import digest, read

from experiments.structure import incident_witness as w

SPEC = Path("docs/incident-shortlist.md")
STUDY = "incident_shortlist"
BUDGETS = (1, 8, 32)
SOURCES = ("image", "image_shift", "layout", "layout_shift")
layout = w.draw.base
store = w.store
ordered = w.ordered


def index(books):
    out = {}
    for code, book in books.items():
        per = defaultdict(set)
        if len(book.logs) == 1:
            per[0].add(w.measure.physical(code, book.logs[0]))
        else:
            for t, indices in book.members.items():
                for i in indices:
                    per[t].add(w.measure.physical(code, book.amounts[i]))
        out[code] = (np.array(sorted(per)), {k: sorted(v) for k, v in per.items()})
    return out


def top(book, sim):
    ids, by_row = book
    seen = {}
    for row in ids[np.argsort(-sim[ids], kind="stable")]:
        for x in by_row[row]:
            seen[x] = None
            if len(seen) == max(BUDGETS):
                return np.array(list(seen))
    return np.array(list(seen))


def prefix(points, truth):
    ok = np.ones(len(points), dtype=bool)
    for a, (k, _, v, length) in zip(points.T, truth, strict=True):
        if k != "seam_equal":
            ok &= np.abs(a - v) * length / (int(k == "ease") + v) <= 3
    return [bool(ok[:n].any()) for n in BUDGETS]


def recall(parts, targets, groups):
    ok = np.zeros((len(parts), len(parts), len(SOURCES), len(BUDGETS)), dtype=bool)
    for i, a in enumerate(parts):
        for j, b in enumerate(targets):
            for m in maps(a, b):
                active = np.ones(ok.shape[2:], dtype=bool)
                for nodes, marks, choices in groups:
                    if nodes[0] not in m:
                        continue
                    truth = [b[m[x]][3] for x in nodes]
                    if (
                        min(
                            ordered.quality(x, y)
                            for x, y in zip(marks, truth, strict=True)
                        )
                        < 3
                    ):
                        active[:] = False
                        break
                    active &= np.array([prefix(p, truth) for p in choices])
                    if not active.any():
                        break
                ok[i, j] |= active
    return [
        [
            int(ordered.bottleneck(ok[:, :, i, j].astype(int)) > 0)
            for j in range(len(BUDGETS))
        ]
        for i in range(len(SOURCES))
    ]


def grade(items, sig, ref, sims, books, bank):
    h, q, d, c, g = items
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
            if key not in cache:
                cache[key] = [top(books[key], s) for s in sims]
            groups.append(
                (
                    [data[1][i][0] for i in row["slots"]],
                    list(map(w.mark, acts)),
                    cache[key],
                )
            )
        parts = ordered.rings(ordered.annotated(data, ops=ops), True)
        result[arm] = recall(parts, targets, groups)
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
        for i in (0, 2):
            delta = a[:, i] - a[:, i + 1]
            ci = cluster([r["group"] for r in rows], delta.tolist())
            for k, v, z in zip(BUDGETS, delta.T, ci, strict=True):
                gain = int((v == 1).sum())
                loss = int((v == -1).sum())
                pairs.append(
                    {
                        "arm": arm,
                        "source": SOURCES[i],
                        "budget": k,
                        "gain": gain,
                        "loss": loss,
                        **{
                            key: z[key]
                            for key in ("groups", "delta_ppm", "lo_ppm", "hi_ppm")
                        },
                        "screen": int(k == 8 and gain - loss >= 5 and z["lo_ppm"] > 0),
                    }
                )
    return {
        "incident_shortlist_scores.csv": scores,
        "incident_shortlist_pairs.csv": pairs,
    }


def run(root, paired, refs, data, features, tower, cells, full, published):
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
    layouts, total, _, books = layout.build(s, model, data, paired)
    lookup = index(books)
    archives = cfg["archives"]
    arc = store.old.bind(root / layout.HEIGHT, archives[layout.HEIGHT])
    tag = {
        "archives": archives,
        "spec": digest(SPEC),
        "code": digest(Path(__file__)),
        "previous": digest(root / w.STUDY / "protocol.json"),
        "helpers": [
            digest(Path(m.__file__)) for m in (layout, layout.prev.previous, w.measure)
        ],
    }

    def neighbor(h):
        x = np.asarray(h["plans"]["height"]["picks"])
        return layout.similarity(layouts, total, (s.offsets[:-1] + x)[x > 0])

    def process(i, items, sig):
        j = (i - 1 + 250) % 500
        shifted = store.old.checked(root / layout.HEIGHT, arc, j + 1)
        sims = (visual[i - 1], visual[j], neighbor(items[0]), neighbor(shifted))
        return {
            "shift": arc[f"case_{j + 1:03d}.json"],
            **grade(items, sig, cohort[i - 1], sims, lookup, model["bank"]),
        }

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
