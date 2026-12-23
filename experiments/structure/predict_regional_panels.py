"""Generate reciprocal panel assemblies from spatially calibrated image evidence."""

import argparse
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import bank_readout as reader
from experiments.structure import regional_panels as fit

base = reader.base
model = reader.model
beam = reader.beam
STUDY = model.STUDY + "/regional_panels"
PRED = "cdc67538e322ef2d641e397c48efbc40030dd630dffa2316f53f0cbf737438a9"
SPEC = Path("docs/regional-panels.md")
ARMS = fit.ARMS


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prior": reader.protocol(features, paired),
        "calibration": digest(Path(fit.__file__)),
        "grouping": digest(Path(fit.topology.__file__)),
        "reader": PRED,
    }


def smoke_test(features, paired, tower, cells):
    bank, options, scores, _ = fit.train(features, paired, tower, cells, True)
    run = fit.decoder(options, scores)
    for i in range(16):
        rows = run(i, bank)
        for r in rows.values():
            for z in r["plans"]:
                reader.verify(z["plan"], bank)
    print("small complete", flush=True)


def run(features, root, paired, tower, cells, published):
    private(root)
    torch.set_num_threads(1)
    ar = beam.src.archive(root, reader.STUDY, reader.protocol(features, paired), PRED)
    out = root / STUDY
    stamp = protocol(features, paired)
    if published and read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    if not published:
        smoke_test(features, paired, tower, cells)
    out.mkdir(exist_ok=True)
    if not published:
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Changed protocol")
    bank, opts, scores, metadata = fit.train(features, paired, tower, cells, False)
    if not published:
        record_json(out / "fit.json", metadata)
    if read(out / "fit.json") != metadata:
        raise ValueError("Changed calibration")
    build = fit.decoder(opts, scores)
    source = digest(out / "protocol.json")
    trained = digest(out / "fit.json")
    for part, ids in (("first", PILOT), ("all", range(1, 501))):
        if part == "all":
            base.check(out, "first")
        if published:
            base.check(out, part)
        files = {"fit.json": trained}
        caps = dict.fromkeys(ARMS, 0)
        for i in ids:
            f = out / f"case_{i:03d}.json"
            b = reader.unpack(checked(*ar, i)["entries"], bank)
            proposals = build(i - 1, b)
            for m, r in proposals.items():
                caps[m] += r["limit"]
                for z in r["plans"]:
                    reader.verify(z["plan"], b)
            z = {
                "rank": i,
                "proposals": proposals,
                "source": source,
                "fit": trained,
                "input": ar[1][f.name],
            }
            if published or (part == "all" and i in PILOT):
                if read(f) != z:
                    raise ValueError("Changed output")
            else:
                record_json(f, z)
            files[f.name] = digest(f)
            if i % 50 == 0:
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
