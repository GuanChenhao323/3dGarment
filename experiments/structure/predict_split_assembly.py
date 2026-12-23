"""Separate image-conditioned star prediction from cyclic seam placement."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import predict_graph_reserve as src

base, reader, model, beam, search = (
    src.base,
    src.reader,
    src.model,
    src.beam,
    src.search,
)
STUDY = model.STUDY + "/split_assembly"
SPEC = Path("docs/split-assembly.md")
PRED = "982029c636a7cd7cbc3841df2854c3c2236124222b677dfc2a58ba3c44e8c8b2"
ARMS = ("flat", "joint", "reserve", "star", "shift")
signature = search.menus.signature


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prior": src.protocol(features, paired),
        "input": PRED,
    }


def fit(raw, w, opts):
    samples = defaultdict(list)
    present = defaultdict(list)
    for (p, v), ids in sorted(raw.items()):
        samples[p, signature(v)].extend(ids)
        present[p].extend(ids)
    offset = {}
    for p, ids in present.items():
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate panel")
        offset[p] = w[:, sorted(ids)].sum(1) - 1
    values = {
        (p, s): offset[p] + w[:, sorted(ix)].sum(1) for (p, s), ix in samples.items()
    }
    return np.round(np.column_stack([values[p, signature(v)] for p, v in opts]), 9)


def name(opts, ids):
    return tuple(sorted((opts[t][0], signature(opts[t][1])) for t in ids))


def key(opts, ids):
    return tuple(sorted((opts[t][0], beam.cycle(opts[t][1])) for t in ids))


def fixed(opts, groups, g, scores, anchor=None):
    ids = beam.prune(opts, [j for z in g for j in groups[z]])
    small = [opts[j] for j in ids]
    if sorted({p for p, _ in small}) != [p for p, _ in g]:
        raise ValueError("No lift")
    states, _, pairs = search.factorize(small)
    if any(s[-1] != len(small) + i for i, s in enumerate(states)):
        raise ValueError("Absent index")
    # All cross-panel pairs here carry nonempty demands on both sides.
    # factorize assigns the empty message label zero. Removing the
    # absence state also removes that label, so pack the rest from zero.
    if any(
        l[-1] or r[-1] or not l[:-1].all() or not r[:-1].all() for _, _, l, r in pairs
    ):
        raise ValueError("Nonconstant adjacency")
    required = (
        [s[:-1] for s in states],
        [beam.cycle(v) for _, v in small],
        [(a, b, l[:-1] - 1, r[:-1] - 1) for a, b, l, r in pairs],
    )
    x = scores[ids]
    prices = search.prices(x[None, :], required)[0]
    ranked, n, cap = search.search(required, x, prices, k=4)
    rows = [{"score": value, "ids": [ids[t] for t in sel]} for value, sel in ranked]
    if anchor is not None and rows:
        if anchor["score"] != rows[0]["score"]:
            raise ValueError("Inconsistent optimal score")
        first = key(opts, anchor["ids"])
        rows = [{k: anchor[k] for k in ("score", "ids")}] + [
            r for r in rows if key(opts, r["ids"]) != first
        ][:3]
    if any(name(opts, r["ids"]) != g for r in rows):
        raise ValueError("Graph drift")
    return {"nodes": n, "limit": int(cap), "rows": rows}


def build(features, paired, tower, cells):
    raw, bank = model.train(paired, 10000)
    opts = sorted({(p, model.untyped(v)) for p, v in raw})
    if len(opts) != 3318:
        raise ValueError("Vocabulary drift")
    groups = defaultdict(list)
    for t, (p, v) in enumerate(opts):
        groups[p, signature(v)].append(t)
    k = model.image.kernel(features, tower, cells, 10000)
    w = model.image.weights(k, np.arange(10000), np.arange(10000, len(k)))
    del k
    stars = fit(raw, w, opts)
    scores = src.prior.fit.ring.fit(raw, w, opts)["plain"]
    del w
    factors = search.factorize(opts)
    states, _, pairs = factors
    cyclic = (states, [beam.cycle(v) for _, v in opts] + [None] * len(states), pairs)
    prices = search.prices(stars, factors)
    plain = search.prices(scores, cyclic)
    cache = {}
    print("fit", stars.shape, len(groups), flush=True)

    def pool(j):
        if j not in cache:
            rows, n, cap = search.search(factors, stars[j], prices[j], k=32)
            cache[j] = {
                "nodes": n,
                "limit": int(cap),
                "pool": [{"score": s, "ids": ids} for s, ids in rows],
            }
        return cache[j]

    def example(i, a, entries):
        b = reader.unpack(entries, bank)
        j = i - 1
        other = (j + 250) % 500
        own = pool(j)
        foreign = pool(other)
        old = a["enumeration"]
        rows, n, cap = search.search(cyclic, scores[j], plain[j], k=16)
        flat = {
            "nodes": n,
            "limit": int(cap),
            "rows": [{"score": s, "ids": ids} for s, ids in rows],
        }
        proposals = {"flat": {"limit": int(cap), "blocks": [flat]}}
        for m, rec, index in (
            ("joint", old, old["choice"]["named"]),
            ("reserve", old, old["choice"]["reserve"]),
            ("star", own, range(min(4, len(own["pool"])))),
            ("shift", foreign, range(min(4, len(foreign["pool"])))),
        ):
            blocks = []
            for pos in index:
                row = rec["pool"][pos]
                g = name(opts, row["ids"])
                blocks.append(
                    fixed(opts, groups, g, scores[j], row if rec is old else None)
                )
            proposals[m] = {
                "limit": int(rec["limit"] or any(t["limit"] for t in blocks)),
                "blocks": blocks,
            }
        for m, proposal in proposals.items():
            top = []
            for block in proposal["blocks"]:
                for rank, r in enumerate(block["rows"]):
                    plan = model.assemble([opts[t] for t in r["ids"]], b, False)
                    reader.verify(plan, b)
                    if src.named(plan) != name(opts, r["ids"]):
                        raise ValueError("Graph mismatch")
                    if (m == "flat" and rank < 4) or (m != "flat" and rank == 0):
                        top.append({"plan": plan, "score": r["score"]})
            ref = {"flat": "cyclic", "joint": "named", "reserve": "reserve"}.get(m)
            if ref and a["proposals"][ref]["plans"] != top:
                raise ValueError("Baseline mismatch " + m)
        return {
            "rank": i,
            "proposals": proposals,
            "enumeration": own,
            "shift_query": other + 1,
        }

    return example


def run(features, root, paired, tower, cells, published):
    private(root)
    torch.set_num_threads(1)
    ar = beam.src.archive(root, src.STUDY, src.protocol(features, paired), PRED)
    old = beam.src.archive(
        root, reader.STUDY, reader.protocol(features, paired), src.prior.PRED
    )
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    example = build(features, paired, tower, cells)
    for part, ids in (("first", PILOT), ("all", range(1, 501))):
        if part == "all":
            base.check(out, "first")
        if published:
            base.check(out, part)
        files = {}
        caps = dict.fromkeys(ARMS, 0)
        for i in ids:
            f = out / f"case_{i:03d}.json"
            a = checked(*ar, i)
            if a["input"][1] != old[1][f.name]:
                raise ValueError("Wrong reader")
            z = example(i, a, checked(*old, i)["entries"])
            z.update(
                source=digest(out / "protocol.json"),
                input=[ar[1][f.name], old[1][f.name]],
            )
            if published or (part == "all" and i in PILOT):
                if read(f) != z:
                    raise ValueError("Changed output")
            else:
                record_json(f, z)
            files[f.name] = digest(f)
            for m in ARMS:
                caps[m] += z["proposals"][m]["limit"]
            if i % 100 == 0:
                print(i, caps, flush=True)
        if not published:
            finish(out, part, files)
        if read(out / part / "done.json")["files"] != files:
            raise ValueError("Changed receipt")
        print(part, digest(out / part / "done.json"), caps, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
