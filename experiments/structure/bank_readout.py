"""Seal the original S84 role and amount choice for every possible local seam."""

import argparse
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import ring_cross as source

beam = source.beam
base = source.base
model = source.model
STUDY = model.STUDY + "/bank_readout"
PRED = "e317c3b7d5c04e30c2361f9492d7cd38dca115568b9edf41e2f464e326dd9e2e"
SPEC = Path("docs/bank-readout.md")


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "reader": digest(Path(beam.reader.__file__)),
        "source": source.protocol(features, paired),
        "input": PRED,
    }


def select(bank, local, i):
    if set(bank) != set(local):
        raise ValueError("Address drift")
    out = []
    for key in sorted(bank):
        scores = local[key]
        if set(scores) != set(bank[key][1]):
            raise ValueError("Role drift")
        c = min(scores, key=lambda r: (-scores[r][i], r))
        out.append([list(key), c, bank[key][1][c]])
    return out


def unpack(entries, bank):
    result = {}
    for k, c, t in entries:
        key = tuple(k)
        if key in result or bank[key][1][c] != t:
            raise ValueError("Incorrect median")
        result[key] = (c, bank[key][1])
    if set(result) != set(bank):
        raise ValueError("Missing address")
    return result


def verify(plan, reader):
    slots, _ = model.extract(beam.reader.drawing.skeleton(plan))
    replay = model.assemble(
        [(p, model.untyped(v)) for p, v in sorted(slots.items())], reader, False
    )
    if replay != plan:
        raise ValueError("Changed emitted program")
    return len(plan["operations"])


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
        raise ValueError("Protocol changed")
    raw, bank = model.train(paired, 10000)
    k = model.image.kernel(features, tower, cells, 10000)
    w = model.image.weights(k, np.arange(10000), np.arange(10000, len(k)))
    del k
    local = beam.reader.tables(raw, w)[1]
    print("addresses", len(bank), flush=True)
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
            entries = select(bank, local, i - 1)
            choices = unpack(entries, bank)
            n = sum(
                verify(x["plan"], choices)
                for arm in a["proposals"].values()
                for x in arm["plans"]
            )
            count += n
            z = {
                "rank": i,
                "entries": entries,
                "checked": n,
                "input": ar[1][f.name],
                "source": digest(out / "protocol.json"),
            }
            if published or (part == "all" and i in PILOT):
                if read(f) != z:
                    raise ValueError("Readout drift")
            else:
                record_json(f, z)
            files[f.name] = digest(f)
            if i % 100 == 0:
                print(i, count, flush=True)
        if not published:
            finish(out, part, files)
        if read(out / part / "done.json")["files"] != files:
            raise ValueError("Receipt mismatch")
        print(part, digest(out / part / "done.json"), count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(k, type=Path)
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
