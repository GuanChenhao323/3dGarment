"""Read frozen seam roles with the intended panel graph and edge placements supplied."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from audit_stitch_novelty import records
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from stitch_topology import structure

from experiments.structure import predict_adjacent_roles as src
from sewable.gen.train import target_of

base, reader, model, beam = src.base, src.reader, src.model, src.beam
STUDY = model.STUDY + "/supplied_roles"
SPEC = Path("docs/supplied-roles.md")
ARMS = src.ARMS
FIXED = src.FIXED


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "prior": src.protocol(features, paired),
        "geometry": digest(paired / "geometry.val.jsonl"),
        "input": FIXED,
    }


def layout(g):
    if "relations" in g:
        raise ValueError("Unexpected instructions")
    sizes, links = structure(g)
    return {"sizes": sizes, "links": [[list(a), list(b), f] for a, b, f in links]}


def placements(a):
    g = {
        "panels": [
            {"name": p, "edges": [["L"] for _ in range(n)]}
            for p, n in a["sizes"].items()
        ],
        "stitches": a["links"],
        "relations": [0] * len(a["links"]),
    }
    panels, _ = model.extract(g)
    context = {k: x for k, x, _ in src.describe(panels.items())}
    result = [None] * len(a["links"])
    for (p, q, _), idx in model.image.groups(a["links"]).items():
        for number, (j, rev) in enumerate(idx, 1):
            k = (p, q, number, a["links"][j][2])
            result[j] = (k, context[k], rev)
    if len(context) != len(result) or None in result:
        raise ValueError("Incomplete seam inventory")
    return result


def predict(a, i, choices, fit):
    codes = {m: [] for m in ARMS}
    missing = []
    for j, (k, x, rev) in enumerate(placements(a)):
        if k not in choices:
            missing.append(j)
            for m in ARMS:
                codes[m].append(0)
            continue
        for m, c in zip(ARMS, [choices[k][0], *fit[k].vote(x, i - 1)], strict=True):
            codes[m].append(model.image.emit(c, choices[k][1][c], rev))
    return {"rank": i, "missing": missing, "ops": codes}


def build(features, paired, tower, cells):
    raw, bank = model.train(paired, 10000)
    k = model.image.kernel(features, tower, cells, 10000)
    w = model.image.weights(k, np.arange(10000), np.arange(10000, len(k)))
    del k
    fitted = src.fit(raw, bank, w)
    source = paired / "geometry.val.jsonl"
    if digest(source) != read(paired / "paired.json")["val"]["geometry"]["sha256"]:
        raise ValueError("Geometry drift")
    layouts = []
    for r in records(source):
        if r["split"] != "val":
            raise ValueError("Unexpected population")
        layouts.append(layout(json.loads(target_of(r))))
    if len(layouts) != 500:
        raise ValueError("Wrong cohort")

    def example(i, entries):
        return predict(layouts[i - 1], i, reader.unpack(entries, bank), fitted)

    return example


def run(features, root, paired, tower, cells, published):
    private(root)
    torch.set_num_threads(1)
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
            z = example(i, checked(*old, i)["entries"])
            z.update(
                source=digest(out / "protocol.json"),
                input=old[1][f.name],
            )
            if published or (part == "all" and i in PILOT):
                if read(f) != z:
                    raise ValueError("Changed output")
            else:
                record_json(f, z)
            files[f.name] = digest(f)
            count += len(z["missing"])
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
