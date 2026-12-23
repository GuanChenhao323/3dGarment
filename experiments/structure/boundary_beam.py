"""Choose a bounded local cyclic panel alphabet and decode reciprocal assemblies."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import port_neighborhood as src

base = src.base
reader = src.reader
model = src.model
profiles = src.src.src
search = profiles.search
STUDY = model.STUDY + "/boundary_beam"
SPEC = Path("docs/boundary-beam.md")
PRED = src.src.PRED
ARMS = ("whole", "raw", "balanced")


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "engine": digest(Path(search.__file__)),
        "parent": src.protocol(features, paired),
        "source": PRED,
    }


def cycle(v):
    seq = tuple(e[1:4] for e in v)
    return min(seq[i:] + seq[:i] for i in range(len(seq)))


def vocabulary(raw, w):
    typed, x, _ = model.prepare(raw, w, True)
    groups = defaultdict(list)
    for j, (p, v) in enumerate(typed):
        groups[p, model.untyped(v)].append(j)
    opts = sorted(groups)
    return opts, np.column_stack([x[:, groups[t]].max(1) for t in opts])


def allocate(opts, states, cycles, prices, anchor, budget):
    ordered = []
    for group in states:
        best = max(int(prices[j]) for j in group)
        ordered.extend((best - int(prices[j]), j) for j in group[:-1])
    keep = set(anchor)
    counts = Counter(opts[j][0] for j in keep)
    seen = {(opts[j][0], cycles[j]) for j in keep}
    for _, j in sorted(ordered):
        if len(keep) >= budget:
            break
        p = opts[j][0]
        k = (p, cycles[j])
        if counts[p] >= 4 or k in seen:
            continue
        keep.add(j)
        counts[p] += 1
        seen.add(k)
    return keep


def requests(p, v):
    by = defaultdict(list)
    for _, q, i, f, _ in v:
        if q and p != q:
            by[q].append((i, f))
    return {(p, q, tuple(sorted(a))) for q, a in by.items()}


def prune(opts, ids):
    asks = {j: requests(*opts[j]) for j in ids}
    while True:
        offered = set().union(*asks.values())
        ok = {
            j: v for j, v in asks.items() if all((q, p, m) in offered for p, q, m in v)
        }
        if len(ok) == len(asks):
            return sorted(ok)
        asks = ok


def decode(opts, cycles, ids, anchor, scores, bank, local, i):
    chosen = prune(opts, ids)
    if not anchor.issubset(chosen):
        raise ValueError("Lost anchor")
    small = [opts[j] for j in chosen]
    states, _, pairs = search.factorize(small)
    factors = states, [cycles[j] for j in chosen] + [None] * len(states), pairs
    x = scores[chosen]
    prices = search.prices(x[None, :], factors)[0]
    ranked, n, stop = search.search(factors, x, prices, k=4)
    plans = []
    for value, sel in ranked:
        plan = model.assemble([small[j] for j in sel], bank, False)
        plan["operations"] = reader.independent(plan, bank, local, i)
        plans.append({"plan": plan, "score": value})
    return {
        "initial": sorted(ids),
        "kept": chosen,
        "plans": plans,
        "nodes": n,
        "limit": int(stop),
    }


def build(features, paired, tower, cells, archive):
    k = model.image.kernel(features, tower, cells, 10000)
    w = model.image.weights(k, np.arange(10000), np.arange(10000, len(k)))
    del k
    raw, bank = model.train(paired, 10000)
    opts, x = vocabulary(raw, w)
    index = {v: j for j, v in enumerate(opts)}
    cycles = [cycle(v) for _, v in opts]
    factors = search.factorize(opts)
    costs = {
        m: search.prices(x, factors, cycles=n) for m, n in (("raw", 0), ("balanced", 4))
    }
    local = reader.tables(raw, w)[1]
    print("vocabulary", len(opts), flush=True)

    def example(i):
        row = checked(*archive, i)
        panels = [
            model.extract(reader.drawing.skeleton(p))[0]
            for p in row["menus"]["typed"]["named"]["plans"]
        ]
        choices = [{index[p, model.untyped(v)] for p, v in d.items()} for d in panels]
        all_ids = set.union(*choices)
        budget = len(all_ids)
        arms = {"whole": all_ids}
        for m, z in costs.items():
            arms[m] = allocate(opts, factors[0], cycles, z[i - 1], choices[0], budget)
        proposals = {
            m: decode(opts, cycles, ids, choices[0], x[i - 1], bank, local, i - 1)
            for m, ids in arms.items()
        }
        active = sorted(set.union(*arms.values()))
        return {
            "rank": i,
            "input": archive[1][f"case_{i:03d}.json"],
            "budget": budget,
            "anchor": sorted(choices[0]),
            "panels": {
                str(j): [opts[j][0], [list(e) for e in opts[j][1]]] for j in active
            },
            "proposals": proposals,
        }

    return example


def run(features, root, paired, tower, cells, published):
    private(root)
    torch.set_num_threads(1)
    parent = src.archive(
        root, profiles.STUDY, profiles.protocol(features, paired), PRED
    )
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    example = build(features, paired, tower, cells, parent)
    for part, ids in (("first", PILOT), ("all", range(1, 501))):
        if part == "all":
            base.check(out, "first")
        if published:
            base.check(out, part)
        files = {}
        stats = Counter()
        for i in ids:
            f = out / f"case_{i:03d}.json"
            z = example(i)
            z["source"] = digest(out / "protocol.json")
            if published or (part == "all" and i in PILOT):
                if read(f) != z:
                    raise ValueError("Changed prediction")
            else:
                record_json(f, z)
            files[f.name] = digest(f)
            for m, v in z["proposals"].items():
                stats[m + "_cap"] += v["limit"]
                stats[m + "_empty"] += int(not v["plans"])
                stats[m + "_short"] += int(len(v["plans"]) < 4)
            if i % 100 == 0:
                print(i, stats, flush=True)
        if not published:
            finish(out, part, files)
        if read(out / part / "done.json")["files"] != files:
            raise ValueError("Receipt mismatch")
        print(part, digest(out / part / "done.json"), stats, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
