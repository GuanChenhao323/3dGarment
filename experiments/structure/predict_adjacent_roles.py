"""Correct image scores with a conditional prior on adjacent seam edges."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import predict_split_assembly as src

base, reader, model, beam = src.base, src.reader, src.model, src.beam
STUDY = model.STUDY + "/adjacent_roles"
SPEC = Path("docs/adjacent-roles.md")
PRED = "e5ea6664a08a12e879f003864c77d22966cec46af4b82a107f6e98e27472f651"
FIXED = src.src.prior.PRED
PLANS = ("flat", "star", "reserve")
ARMS = ("original", "address", "size", "adjacent", "structure", "shift")
DEPTH = (0, 1, 3)


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "parent": src.protocol(features, paired),
        "inputs": [PRED, FIXED],
    }


def side(p, v, j):
    peer = v[j][1]
    coarse = []
    fine = []
    for k in (j - 1, (j + 1) % len(v)):
        _, q, _, flip, _ = v[k]
        kind = 0 if not q else 1 if q == p else 2 if q == peer else 3
        coarse.append((kind, flip))
        fine.append((q, flip))
    return len(v), tuple(coarse), tuple(fine)


def describe(panels):
    ends = defaultdict(dict)
    counts = defaultdict(int)
    for p, v in panels:
        for key, j, rev in model.contacts(p, v):
            if rev in ends[key]:
                raise ValueError("Repeated contact")
            ends[key][rev] = side(p, v, j)
            if not rev:
                counts[key[:2]] += 1
    for key, sides in sorted(ends.items()):
        if set(sides) != {0, 1}:
            raise ValueError("Unpaired ends")
        a, b = sides[0], sides[1]
        ctx = ((a[0], b[0], counts[key[:2]]), (a[1], b[1]), (a[2], b[2]))
        yield key[:4], ctx, key[4]


def examples(raw, n):
    panels = [[] for _ in range(n)]
    for option, ids in raw.items():
        for i in ids:
            panels[i].append(option)
    table = defaultdict(list)
    for i, chart in enumerate(panels):
        for key, x, c in describe(chart):
            table[key].append((i, x, c))
    return table


class Conditional:
    def __init__(self, samples, w):
        self.counts = {}
        ids, contexts, roles = zip(*samples, strict=True)
        if len(ids) != len(set(ids)):
            raise ValueError("Repeated training address")
        self.codes = sorted(set(roles))
        self.memo = {}
        if len(self.codes) == 1:
            return
        for x, c in zip(contexts, roles, strict=True):
            for d in range(4):
                k = x[:d]
                if k not in self.counts:
                    self.counts[k] = np.zeros(5)
                self.counts[k][c] += 1
        priors = np.stack([self.prior(x) for x in contexts])
        errors = np.eye(5)[list(roles), None, :] - priors
        self.residual = (w[:, list(ids)] @ errors.reshape(len(ids), -1)).reshape(
            len(w), len(DEPTH), 5
        )

    def prior(self, x):
        if x not in self.memo:
            p = self.counts[()] / sum(self.counts[()])
            values = [p]
            for depth in range(1, 4):
                z = self.counts.get(x[:depth])
                if z is not None:
                    p = (z + 12 * p) / (sum(z) + 12)
                if depth in DEPTH:
                    values.append(p)
            self.memo[x] = np.stack(values)
        return self.memo[x]

    def vote(self, x, i):
        if len(self.codes) == 1:
            return [self.codes[0]] * 5
        prior = self.prior(x)
        j = (i + len(self.residual) // 2) % len(self.residual)
        scores = np.vstack(
            (prior + self.residual[i], prior[-1], prior[-1] + self.residual[j, -1])
        )
        if not np.isfinite(scores).all():
            raise ValueError("Invalid regression")
        best = np.argmax(np.round(scores[:, self.codes], 9), axis=1)
        return [self.codes[t] for t in best]


def fit(raw, bank, w):
    table = examples(raw, w.shape[1])
    if set(table) != set(bank) or sum(map(len, table.values())) != 301662:
        raise ValueError("Training support")
    result = {key: Conditional(rows, w) for key, rows in table.items()}
    if any(v.codes != sorted(bank[k][1]) for k, v in result.items()):
        raise ValueError("Missing roles")
    return result


def items(a, m):
    return [r for block in a["proposals"][m]["blocks"] for r in block["rows"]]


def emit(keys, codes, bank):
    return [
        model.image.emit(c, bank[k][1][c], 0) for k, c in zip(keys, codes, strict=True)
    ]


def build(features, paired, tower, cells):
    raw, bank = model.train(paired, 10000)
    opts = sorted({(p, model.untyped(v)) for p, v in raw})
    k = model.image.kernel(features, tower, cells, 10000)
    w = model.image.weights(k, np.arange(10000), np.arange(10000, len(k)))
    del k
    fitted = fit(raw, bank, w)
    print(
        "addresses",
        len(fitted),
        sum(len(z.codes) > 1 for z in fitted.values()),
        flush=True,
    )

    def example(i, a, entries):
        choices = reader.unpack(entries, bank)
        cache = {}
        unique = {}
        indexes = {}
        outputs = []
        for m in PLANS:
            indexes[m] = []
            for v in items(a, m):
                ids = tuple(v["ids"])
                indexes[m].append(unique.setdefault(ids, len(unique)))
                if unique[ids] < len(outputs):
                    continue
                selected = [opts[t] for t in ids]
                plan = model.assemble(selected, choices, False)
                keys = []
                codes = {m: [] for m in ARMS}
                for key, x, _ in describe(selected):
                    if (key, x) not in cache:
                        cache[key, x] = [choices[key][0], *fitted[key].vote(x, i - 1)]
                    keys.append(key)
                    for name, c in zip(ARMS, cache[key, x], strict=True):
                        codes[name].append(c)
                if emit(keys, codes["original"], bank) != plan["operations"]:
                    raise ValueError("Address order")
                outputs.append({"ids": list(ids), "roles": codes})
        return {"rank": i, "outputs": outputs, "indexes": indexes}

    return example


def run(features, root, paired, tower, cells, published):
    private(root)
    torch.set_num_threads(1)
    ar = beam.src.archive(root, src.STUDY, src.protocol(features, paired), PRED)
    old = beam.src.archive(root, reader.STUDY, reader.protocol(features, paired), FIXED)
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
        count = 0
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
            count += len(z["outputs"])
            if i % 100 == 0:
                print(i, count, flush=True)
        if not published:
            finish(out, part, files)
        if read(out / part / "done.json")["files"] != files:
            raise ValueError("Changed receipt")
        print(part, digest(out / part / "done.json"), count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
