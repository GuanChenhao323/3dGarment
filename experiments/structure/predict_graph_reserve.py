"""Return diverse anonymous assembly graphs while retaining the image winner."""

import argparse
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import neighborhood_exact as iso
from experiments.structure import predict_regional_panels as prior

base = prior.base
reader = prior.reader
model = prior.model
beam = prior.beam
search = beam.search
STUDY = model.STUDY + "/graph_reserve"
SPEC = Path("docs/graph-reserve.md")
PRED = "4529b0fa05948912a225b3b57405c1a9077f4fa612977567cfad369b5b5c55df"
ARMS = ("cyclic", "named", "anonymous", "reserve", "shift")
K = 32


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prior": prior.protocol(features, paired),
        "iso": digest(Path(iso.__file__)),
        "networkx": nx.__version__,
        "input": PRED,
    }


def named(plan):
    counts = {p: [] for p in plan["slots"]}
    for (p, _), (q, _), _ in plan["stitches"]:
        counts[p].append(q)
        counts[q].append(p)
    return tuple(sorted((p, tuple(sorted(v))) for p, v in counts.items()))


def training(raw, n):
    graphs = [{} for _ in range(n)]
    for (p, v), rows in raw.items():
        neighbors = tuple(sorted(e[1] for e in v if e[1]))
        for i in rows:
            if p in graphs[i]:
                raise ValueError("Duplicate training slot")
            graphs[i][p] = neighbors
    if any(not g for g in graphs):
        raise ValueError("Empty training graph")
    return sorted({tuple(sorted(g.items())) for g in graphs})


class Registry:
    def __init__(self, train):
        self.cat = iso.Refined()
        self.ids = {}
        self.known = {self.identity(g) for g in train}

    def identity(self, g):
        if g not in self.ids:
            counts = {p: Counter(v) for p, v in g}
            pairs = []
            for p, d in counts.items():
                for q, num in d.items():
                    if counts[q][p] != num or (p == q and num % 2):
                        raise ValueError("Unpaired demand")
                    if p <= q:
                        pairs.extend([(p, q)] * (num if p != q else num // 2))
            self.ids[g] = self.cat.graph_id(counts, pairs)
        return self.ids[g]

    def describe(self, graphs):
        local = {}
        meta = []
        for name in graphs:
            idx = self.identity(name)
            meta.append(
                {
                    "class": local.setdefault(idx, len(local)),
                    "novel": int(idx not in self.known),
                }
            )
        return meta


def select(meta):
    seen = set()
    unique = []
    for j, z in enumerate(meta):
        if z["class"] not in seen:
            unique.append(j)
            seen.add(z["class"])
    reserve = set(unique[:1])
    reserve.update([j for j in unique if meta[j]["novel"]][:2])
    for j in unique:
        if len(reserve) == 4:
            break
        reserve.add(j)
    return {
        "named": list(range(min(4, len(meta)))),
        "anonymous": unique[:4],
        "reserve": sorted(reserve),
    }


def build(features, paired, tower, cells):
    raw, bank = model.train(paired, 10000)
    opts = sorted({(p, model.untyped(v)) for p, v in raw})
    if len(opts) != 3318:
        raise ValueError("Wrong vocabulary")
    cat = Registry(training(raw, 10000))
    print("training graphs", len(cat.ids), len(cat.known), flush=True)
    k = model.image.kernel(features, tower, cells, 10000)
    w = model.image.weights(k, np.arange(10000), np.arange(10000, len(k)))
    del k
    scores = prior.fit.ring.fit(raw, w, opts)["plain"]
    del w
    factors = search.factorize(opts)
    prices = search.prices(scores, factors)
    ranked = {}
    print("fit", scores.shape, flush=True)

    def pool(j):
        if j not in ranked:
            rows, n, cap = search.search(
                factors, scores[j], prices[j], k=K, limit=20000
            )
            names = [
                named(model.assemble([opts[t] for t in ids], bank, False))
                for _, ids in rows
            ]
            if len(names) != len(set(names)) or not names:
                raise ValueError("Invalid graph enumeration")
            meta = cat.describe(names)
            ranked[j] = {
                "nodes": n,
                "limit": int(cap),
                "pool": [
                    {**z, "score": cost, "ids": ids}
                    for z, (cost, ids) in zip(meta, rows, strict=True)
                ],
                "choice": select(meta),
            }
        return ranked[j]

    def example(i, a, entries):
        b = reader.unpack(entries, bank)
        own = pool(i - 1)
        other = pool((i - 1 + 250) % 500)

        def emit(record, method):
            items = []
            for pos in record["choice"][method]:
                item = record["pool"][pos]
                plan = model.assemble([opts[t] for t in item["ids"]], b, False)
                reader.verify(plan, b)
                items.append({"score": item["score"], "plan": plan})
            return {"plans": items, "limit": record["limit"], "nodes": record["nodes"]}

        proposals = {"cyclic": a["proposals"]["global"]}
        for v in proposals["cyclic"]["plans"]:
            reader.verify(v["plan"], b)
        proposals.update({m: emit(own, m) for m in own["choice"]})
        proposals["shift"] = emit(other, "reserve")
        if any(
            proposals[m]["plans"][0] != proposals["cyclic"]["plans"][0]
            for m in own["choice"]
        ):
            raise ValueError("Changed top prediction")
        cyclic = cat.describe([named(z["plan"]) for z in proposals["cyclic"]["plans"]])
        return {
            "rank": i,
            "proposals": proposals,
            "cyclic": cyclic,
            "enumeration": own,
            "shift_query": (i - 1 + 250) % 500 + 1,
            "shift": [other["pool"][j] for j in other["choice"]["reserve"]],
        }

    return example


def run(features, root, paired, tower, cells, published):
    private(root)
    torch.set_num_threads(1)
    ar = beam.src.archive(root, prior.STUDY, prior.protocol(features, paired), PRED)
    old = beam.src.archive(
        root, reader.STUDY, reader.protocol(features, paired), prior.PRED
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
            if a["input"] != old[1][f.name]:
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
