"""Spend only the local budget released by reciprocal pruning."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import boundary_beam as beam
from experiments.structure import grade_boundary_beam as earlier

base = beam.base
model = beam.model
STUDY = model.STUDY + "/beam_bundle"
SPEC = Path("docs/beam-bundle.md")
ARMS = ("refill", "bundle")


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": beam.protocol(features, paired),
        "input": earlier.PRED,
    }


def allocate(opts, cycles, requests, order, initial, budget, bundle):
    kept = set(initial)
    counts = Counter(opts[j][0] for j in kept)
    keys = {(opts[j][0], cycles[j]) for j in kept}
    supplied = set().union(*(requests[j] for j in kept))
    peers = defaultdict(list)
    for j in order:
        for token in requests[j]:
            peers[token].append(j)
    if len(keys) != len(kept):
        raise ValueError("Repeated cyclic panel")

    def attempt(seed):
        extra = set()
        offers = set()
        used = Counter()
        fresh = set()
        todo = set()

        def eligible(j):
            p = opts[j][0]
            key = p, cycles[j]
            return counts[p] + used[p] < 4 and key not in keys and key not in fresh

        def add(j):
            p = opts[j][0]
            extra.add(j)
            used[p] += 1
            fresh.add((p, cycles[j]))
            offers.update(requests[j])
            todo.update((b, a, m) for a, b, m in requests[j])
            todo.difference_update(supplied)
            todo.difference_update(offers)

        if not eligible(seed):
            return 0
        add(seed)
        while todo and bundle and len(kept) + len(extra) < budget:
            j = next((v for v in peers[min(todo)] if eligible(v)), None)
            if j is None:
                break
            add(j)
        if not todo:
            kept.update(extra)
            supplied.update(offers)
            counts.update(used)
            keys.update(fresh)
        return 1

    attempts = 0
    for seed in order[: budget * 4]:
        if len(kept) >= budget:
            break
        attempts += attempt(seed)
    return kept, attempts


def run(features, root, paired, tower, cells, published):
    private(root)
    torch.set_num_threads(1)
    prior = beam.src.archive(
        root, beam.STUDY, beam.protocol(features, paired), earlier.PRED
    )
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Source drift")
    k = model.image.kernel(features, tower, cells, 10000)
    w = model.image.weights(k, np.arange(10000), np.arange(10000, len(k)))
    del k
    raw, bank = model.train(paired, 10000)
    opts, x = beam.vocabulary(raw, w)
    cycles = [beam.cycle(v) for _, v in opts]
    requests = [beam.requests(p, v) for p, v in opts]
    factors = beam.search.factorize(opts)
    z = beam.search.prices(x, factors)
    deficit = np.zeros_like(x, dtype=np.int64)
    for group in factors[0]:
        deficit[:, group[:-1]] = z[:, group].max(1)[:, None] - z[:, group[:-1]]
    orders = np.argsort(deficit, axis=1, kind="stable").tolist()
    local = beam.reader.tables(raw, w)[1]
    for part, ids in (("first", PILOT), ("all", range(1, 501))):
        if part == "all":
            base.check(out, "first")
        if published:
            base.check(out, part)
        files = {}
        stats = Counter()
        for i in ids:
            a = checked(*prior, i)
            anchor = set(a["anchor"])
            old = a["proposals"]["balanced"]
            initial = set(old["kept"])

            def decode(ids, i=i, anchor=anchor):
                return beam.decode(
                    opts, cycles, ids, anchor, x[i - 1], bank, local, i - 1
                )

            if decode(set(old["initial"])) != old:
                raise ValueError("Baseline drift")
            u = set(initial)
            proposals = {}
            for m in ARMS:
                pool, n = allocate(
                    opts,
                    cycles,
                    requests,
                    orders[i - 1],
                    initial,
                    a["budget"],
                    m == "bundle",
                )
                r = decode(pool)
                if r["initial"] != r["kept"] or not initial.issubset(pool):
                    raise ValueError("Lost support")
                proposals[m] = {**r, "attempts": n}
                u.update(pool)
                stats[m + "_extra"] += len(pool) - len(initial)
                stats[m + "_limits"] += r["limit"]
            f = out / f"case_{i:03d}.json"
            obj = {
                "source": digest(out / "protocol.json"),
                "rank": i,
                "input": prior[1][f.name],
                "budget": a["budget"],
                "anchor": a["anchor"],
                "proposals": proposals,
                "panels": {
                    str(j): [opts[j][0], [list(e) for e in opts[j][1]]]
                    for j in sorted(u)
                },
            }
            if published or (part == "all" and i in PILOT):
                if read(f) != obj:
                    raise ValueError("Prediction drift")
            else:
                record_json(f, obj)
            files[f.name] = digest(f)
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
