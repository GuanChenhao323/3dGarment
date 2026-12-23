"""Test template-slot cyclic scoring while holding an image-generated pool fixed."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import boundary_beam as beam

base = beam.base
model = beam.model
STUDY = model.STUDY + "/cyclic_evidence"
SPEC = Path("docs/cyclic-evidence.md")
EXTRA = Path("docs/slot-ceiling.md")
PRED = "5d5dfdf250ba92dc0344bdb41454169a2b2d6c2dceb527cd1c721bc959d8786e"
FIXED = ("old", "old_shift", "cycle", "cycle_shift")
ARMS = (*FIXED, "rebuild")


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "extra": digest(EXTRA),
        "source": beam.protocol(features, paired),
        "input": PRED,
    }


def pooled(raw, w, opts):
    occupied = defaultdict(list)
    events = defaultdict(list)
    for (p, v), ids in raw.items():
        occupied[p].extend(ids)
        events[p, beam.cycle(v)].extend(ids)
    if any(len(set(ids)) != len(ids) for ids in occupied.values()):
        raise ValueError("Duplicate slot")
    presence = {p: w[:, sorted(ids)].sum(1) for p, ids in occupied.items()}
    values = {
        k: w[:, sorted(ids)].sum(1) + presence[k[0]] - 1 for k, ids in events.items()
    }
    return np.round(np.column_stack([values[p, beam.cycle(v)] for p, v in opts]), 9)


def expanded(cycles, states, prices, anchor, limit):
    selected = set(anchor)
    for group in states:
        active = {cycles[j] for j in group[:-1] if j in anchor}
        for j in sorted(group[:-1], key=lambda j: (-int(prices[j]), j)):
            if len(active) >= limit:
                break
            if cycles[j] not in active:
                selected.add(j)
                active.add(cycles[j])
    return sorted(selected)


def build(features, paired, tower, cells):
    k = model.image.kernel(features, tower, cells, 10000)
    w = model.image.weights(k, np.arange(10000), np.arange(10000, len(k)))
    del k
    raw, bank = model.train(paired, 10000)
    opts, x = beam.vocabulary(raw, w)
    y = pooled(raw, w, opts)
    cycles = [beam.cycle(v) for _, v in opts]
    f = beam.search.factorize(opts)
    px, py = (beam.search.prices(z, f) for z in (x, y))
    local = beam.reader.tables(raw, w)[1]

    def example(i, a):
        anchor = set(a["anchor"])
        original = a["proposals"]["balanced"]
        old = set(original["initial"])
        j = i - 1
        shift = (j + 250) % 500
        if beam.allocate(opts, f[0], cycles, px[j], anchor, a["budget"]) != old:
            raise ValueError("Allocation drift")
        extra = {
            "four": expanded(cycles, f[0], px[j], anchor, 4),
            "sixteen": expanded(cycles, f[0], px[j], anchor, 16),
            "shift": expanded(cycles, f[0], px[shift], anchor, 4),
        }
        if not old.issubset(extra["four"]) or not set(extra["four"]).issubset(
            extra["sixteen"]
        ):
            raise ValueError("Non-nested allocation")
        proposals = {}
        scores = {}
        union = set()
        for m, z in zip(ARMS, (x[j], x[shift], y[j], y[shift], y[j]), strict=True):
            indices = (
                old
                if m != "rebuild"
                else beam.allocate(opts, f[0], cycles, py[j], anchor, a["budget"])
            )
            r = beam.decode(opts, cycles, indices, anchor, z, bank, local, j)
            if m == "old" and r != original:
                raise ValueError("Baseline replay drift")
            if m in FIXED:
                if r["kept"] != original["kept"]:
                    raise ValueError("Wrong options")
                scores[m] = {
                    str(t): round(float(z[t]) * beam.search.SCALE) for t in r["kept"]
                }
            proposals[m] = r
            union.update(indices)
        return {
            "rank": i,
            "budget": a["budget"],
            "anchor": a["anchor"],
            "proposals": proposals,
            "scores": scores,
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
    ar = beam.src.archive(root, beam.STUDY, beam.protocol(features, paired), PRED)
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
