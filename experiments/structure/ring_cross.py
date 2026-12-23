"""Cross sealed panel banks and selection objectives before reading any targets."""

import argparse
from pathlib import Path

import numpy as np
import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import ring_credit as source

beam = source.beam
base = source.base
model = source.model
STUDY = model.STUDY + "/ring_cross"
PRED = "34160bbe1916d12d5c3042d95a220bd58ddea291cb47de0a43b6257027110036"
SPEC = Path("docs/ring-cross.md")
RULES = ("old", "plain", "pair")
ARMS = tuple(f"{p}_{q}" for p in RULES for q in RULES)


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "source": source.protocol(features, paired),
        "input": PRED,
    }


def cross(archive, decode):
    choices = {}
    for bank in RULES:
        base_arm = archive["proposals"][bank]
        for score in RULES:
            r = decode(set(base_arm["initial"]), score)
            if bank == score and r != base_arm:
                raise ValueError("Changed diagonal")
            if r["kept"] != base_arm["kept"] or r["initial"] != base_arm["initial"]:
                raise ValueError("Different options")
            choices[bank + "_" + score] = r
    return choices


def build(features, paired, tower, cells):
    k = model.image.kernel(features, tower, cells, 10000)
    w = model.image.weights(k, np.arange(10000), np.arange(10000, len(k)))
    del k
    raw, bank = model.train(paired, 10000)
    opts, x = beam.vocabulary(raw, w)
    scores = {"old": x, **source.fit(raw, w, opts)}
    cycles = [beam.cycle(v) for _, v in opts]
    local = beam.reader.tables(raw, w)[1]

    def example(i, a):
        def decode(indices, m):
            return beam.decode(
                opts,
                cycles,
                indices,
                set(a["anchor"]),
                scores[m][i - 1],
                bank,
                local,
                i - 1,
            )

        return {"rank": i, "proposals": cross(a, decode)}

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
