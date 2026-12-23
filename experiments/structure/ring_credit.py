"""Share image evidence across adjacent panel contacts with the original S79 budgets."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from scipy.sparse import csr_matrix

from experiments.structure import cyclic_evidence as source

beam = source.beam
base = source.base
model = source.model
STUDY = model.STUDY + "/ring_credit"
PRED = "b3d6a0a54032f2462e75806a8634587746fb2d9b710ce96d81190fe89494f064"
SPEC = Path("docs/ring-credit.md")
ARMS = ("old", "single", "plain", "pair")


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": source.protocol(features, paired),
        "input": PRED,
    }


def overlap(variants, typed, pair):
    index = {}
    columns = []
    data = []
    ptr = [0]
    for v in variants:
        row = [e[1:] if typed else e[1:4] for e in v]
        if not row:
            raise ValueError("Empty panel")
        tokens = zip(row, row[1:] + row[:1], strict=True) if pair else row
        for key, n in sorted(Counter(tokens).items()):
            for depth in range(n):
                columns.append(index.setdefault((key, depth), len(index)))
                data.append(len(row) ** -0.5)
        ptr.append(len(columns))
    a = csr_matrix((data, columns, ptr), shape=(len(variants), len(index)))
    return (a @ a.T).tocsr()


def fit(raw, w, opts):
    grouped = defaultdict(list)
    for p, v in sorted(raw):
        grouped[p].append(v)
    index = {z: j for j, z in enumerate(opts)}
    result = {m: np.full((len(w), len(opts)), -np.inf) for m in ARMS[1:]}
    for p, variants in grouped.items():
        mass = np.stack([w[:, sorted(raw[p, v])].sum(1) for v in variants])
        total = mass.sum(0)
        curves = defaultdict(list)
        for j, v in enumerate(variants):
            curves[tuple(e[0] for e in v)].append(j)
        shared = np.empty_like(mass)
        for ids in curves.values():
            shared[ids] = 3 * total - 3 + mass[ids].sum(0)
        for adjacent in (False, True):
            plain = overlap(variants, False, adjacent) @ mass
            typed = overlap(variants, True, adjacent) @ mass
            values = {"pair" if adjacent else "single": shared + plain + typed}
            if adjacent:
                values["plain"] = shared + 2 * plain
            for j, v in enumerate(variants):
                out = index[p, model.untyped(v)]
                for m, y in values.items():
                    np.maximum(result[m][:, out], y[j], out=result[m][:, out])
    if any(not np.isfinite(z).all() for z in result.values()):
        raise ValueError("Invalid state")
    return {m: np.round(z, 9) for m, z in result.items()}


def build(features, paired, tower, cells):
    k = model.image.kernel(features, tower, cells, 10000)
    w = model.image.weights(k, np.arange(10000), np.arange(10000, len(k)))
    del k
    raw, bank = model.train(paired, 10000)
    opts, x = beam.vocabulary(raw, w)
    scores = {"old": x, **fit(raw, w, opts)}
    cycles = [beam.cycle(v) for _, v in opts]
    f = beam.search.factorize(opts)
    prices = {m: beam.search.prices(z, f) for m, z in scores.items()}
    before = beam.search.prices(x, f, cycles=0)
    local = beam.reader.tables(raw, w)[1]

    def example(i, a):
        anchor = set(a["anchor"])
        j = i - 1
        proposals = {}
        extra = {"before": source.expanded(cycles, f[0], before[j], anchor, 4)}
        union = set()
        for m, z in scores.items():
            price = prices[m][j]
            ids = beam.allocate(opts, f[0], cycles, price, anchor, a["budget"])
            r = beam.decode(opts, cycles, ids, anchor, z[j], bank, local, j)
            large = source.expanded(cycles, f[0], price, anchor, 4)
            if not ids.issubset(large):
                raise ValueError("Bank not nested")
            if m == "old" and (
                r != a["proposals"]["old"] or large != a["extra"]["four"]
            ):
                raise ValueError("Changed parent")
            proposals[m] = r
            extra[m] = large
            union.update(ids)
        return {
            "rank": i,
            "budget": a["budget"],
            "anchor": a["anchor"],
            "proposals": proposals,
            "extra": extra,
            "panels": {
                str(t): [opts[t][0], [list(e) for e in opts[t][1]]]
                for t in sorted(union)
            },
        }

    return example


def run(features, root, paired, tower, cells, published):
    private(root)
    torch.set_num_threads(1)
    ar = beam.src.archive(root, source.STUDY, source.protocol(features, paired), PRED)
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
            z = example(i, checked(*ar, i))
            z.update(source=digest(out / "protocol.json"), input=ar[1][f.name])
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
