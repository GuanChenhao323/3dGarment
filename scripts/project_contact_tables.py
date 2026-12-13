"""Blind action lookups for the frozen contact-order global beam."""

import argparse
import hashlib
import json
from pathlib import Path

from action_lookup import METHODS, predict
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_contact_continuations import SIZE, candidates
from draw_port_stream import checked
from free_pair_readout import project
from predict_stitch_program import digest, read, record_json
from project_action_lookup import training
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand


def instructions(obj, codes):
    keys = sorted(pair(a, b) for a, b, _ in obj["stitches"])
    ops = (
        sorted(expand(obj, codes), key=lambda v: pair(*v[1:3]))
        if any(codes)
        else [["seam_equal", *k] for k in keys]
    )
    if [pair(*v[1:3]) for v in ops] != keys or len(codes) != len(keys):
        raise ValueError("Different stitch addresses")
    return ops


def proposals(tables, seq, entry):
    if entry["status"] != "ok":
        if entry["status"] != "empty" or seq is not None:
            raise ValueError("Unexpected failure")
        return {"status": "empty", "count": 0, "hits": 0, "n": 0}
    key, links, rules, count, hits = predict(seq, tables)
    drawing = entry["drafts"]["free"]
    obj = drawing["geometry"]
    if drawing["status"] != "ok" or compact(links) != compact(obj["stitches"]):
        raise ValueError("Changed drawing or pointers")
    p = parse_output(compact(obj), "geometry")[0]
    rules.update(post=[0] * len(links), fixed=entry["rules"])
    ops = {m: instructions(obj, v) for m, v in rules.items()}
    steps = project(ops, p)
    for m in ("post", "fixed"):
        if json.loads(compact(steps[m])) != entry["steps"][m]:
            raise ValueError("Changed original projection")
    return {
        "status": "ok",
        "stream": hashlib.sha256(key).hexdigest(),
        "count": count,
        "hits": hits,
        "n": len(links),
        "ops": ops,
        "steps": {m: steps[m] for m in METHODS},
    }


def run(data, full, draw, out, first):
    meta = read(draw / "protocol.json")
    before = read(full / "all/done.json")
    src = read(draw / "all/done.json")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["full"] != digest(full / "all/done.json")
        or meta["code"]
        != digest(Path(__file__).with_name("draw_contact_continuations.py"))
        or meta["helpers"] != signature(meta["helpers"])
        or src["source"] != digest(draw / "protocol.json")
        or before["source"] != digest(full / "protocol.json")
    ):
        raise ValueError("Different source")
    tab = training(data, meta["paired"])
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "action_lookup",
                    "project_action_lookup",
                    "draw_contact_continuations",
                    "free_pair_readout",
                    "free_boundary_lengths",
                    "run_free_boundary",
                    "panel_interfaces",
                    "anonymous_pattern",
                    "draw_port_stream",
                )
            ),
            "paired": meta["paired"],
            "source": digest(draw / "all/done.json"),
            "training": digest(data / "protocol.json"),
            "sizes": [len(v) for v in tab],
        },
    )
    stamp = digest(out / "protocol.json")
    if not first:
        pilot = read(out / "first/done.json")
        if pilot["source"] != stamp:
            raise ValueError("Changed pilot")
    files = {}
    for i in range(1, 1 + (8 if first else SIZE)):
        name = f"case_{i:03d}.json"
        f = f"internal_{i:03d}.json"
        raw = checked(draw, src["files"], i)
        if (
            not raw["input"] == digest(full / f) == before["files"][f]
            or raw["owners"]["beam"] != "beam"
        ):
            raise ValueError("Wrong beam")
        seq = candidates(read(full / f))["beam"]
        if not first and i <= 8:
            r = checked(out, pilot["files"], i)
            if r["input"] != src["files"][name]:
                raise ValueError("Changed pilot inputs")
        else:
            result = proposals(tab, seq, raw["entries"]["beam"])
            row = {"rank": i, "source": stamp, "input": src["files"][name], **result}
            record_json(out / name, json.loads(compact(row)))
        files[name] = digest(out / name)
        if i % 8 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "full", "draw", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
