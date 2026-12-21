"""Project Consensus commands on the unchanged Plain drawing before evaluation."""

import argparse
from pathlib import Path

import torch
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import late_port_reader as reader
from sewable.gen.stitch_program import compact

model = reader.drawing
base = model.base
STUDY = reader.model.STUDY + "/late_draw"
LATE = "6f248c8a221f5bbcd4d60fdd2ff0a9056202cbd625f6d387dc27257472adedd7"
DRAW = "595a7b74a7bc9ecb776ad509c40b5510266d7eb4041426f79c7ac9b4bcff651a"


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "draw": DRAW,
        "late": LATE,
        "model": model.protocol(features, paired),
        "reader": reader.protocol(features, paired),
    }


def archives(root, features, paired):
    plans = model.sources(features, root, paired)
    inputs = [plans]
    for study, stamp, h in [
        (model.STUDY, model.protocol(features, paired), DRAW),
        (reader.STUDY, reader.protocol(features, paired), LATE),
    ]:
        folder = root / study
        if (
            read(folder / "protocol.json") != stamp
            or digest(folder / "all/done.json") != h
        ):
            raise ValueError("Changed parent")
        for part in ("first", "all"):
            base.check(folder, part)
        files = read(folder / "all/done.json")["files"]
        if any(
            files[k] != v for k, v in read(folder / "first/done.json")["files"].items()
        ):
            raise ValueError("Pilot drift")
        inputs.append((folder, files))
    return inputs


def execute(entry, plan, codes):
    if len(codes) != len(plan["stitches"]) or "owner" in entry:
        raise ValueError("Unexpected plain layout")
    if entry["status"] != "ok" or plan["operations"] == codes:
        return {"owner": "plain"}
    if codes == [0] * len(codes):
        return {"owner": "equal"}
    raw = {"status": "ok", "geometry": entry["geometry"]}
    return {
        "program": model.project.solve(raw, {"program": codes})["solutions"]["program"]
    }


def inputs(archives, i):
    key = f"case_{i:03d}.json"
    plans, draw, p = [checked(*x, i) for x in archives]
    hashes = [x[1][key] for x in archives]
    if draw["input"] != hashes[0] or p["input"] != hashes[0]:
        raise ValueError("Layout drift")
    return (
        hashes,
        draw["drawings"]["plain"],
        plans["plans"]["plain"],
        p["codes"]["late"],
    )


def run(features, root, paired, first, published):
    private(root)
    torch.set_num_threads(1)
    if first and published:
        raise ValueError("Full replay only")
    src = archives(root, features, paired)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Protocol drift")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    files = {}
    for i in PILOT if first else range(1, 501):
        f = out / f"case_{i:03d}.json"
        hashes, entry, plan, codes = inputs(src, i)
        obj = {
            "rank": i,
            "input": hashes,
            "source": digest(out / "protocol.json"),
            "result": execute(entry, plan, codes),
        }
        if published or (not first and i in PILOT):
            if compact(read(f)) != compact(obj):
                raise ValueError("Solution drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        if i % 50 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, files)
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "root", "paired"):
        p.add_argument(key, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
