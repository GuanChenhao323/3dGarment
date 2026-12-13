"""Project training-only action lookups onto the same closed geometry as Separate."""

import argparse
import hashlib
import json
from itertools import pairwise
from pathlib import Path

import numpy as np
from action_lookup import METHODS, predict, train
from compare_vertex_transfer import inputs
from compare_visible_repairs import pair
from direct_gather_mode import finish
from draw_live_address import selected
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from run_free_boundary import attempt
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact, expand


def training(data, paired):
    meta = read(data / "protocol.json")
    if (
        meta["paired"] != paired
        or meta["pilot"]
        or any(
            meta["files"][k] != digest(data / k) for k in ("shapes.npz", "program.npy")
        )
    ):
        raise ValueError("Wrong training source")
    y = np.load(data / "program.npy", allow_pickle=False)
    with np.load(data / "shapes.npz", allow_pickle=False) as a:
        seq = a["steps"][:, 0]
        offsets = a["offsets"]
    if len(offsets) != 10001 or offsets[-1] != len(seq) or len(y) != len(seq):
        raise ValueError("Wrong training size")
    return train((seq[i:j].tolist(), y[i:j]) for i, j in pairwise(offsets))


def generate(tables, t, d, prior):
    if d["status"] != "ok":
        return {
            "stream": None,
            "count": 0,
            "hits": 0,
            "n": 0,
            "owners": dict.fromkeys(METHODS, "post"),
            "entries": {},
        }
    key, stitches, rules, count, hits = predict(t, tables)
    obj = d["geometry"]
    if compact(stitches) != compact(obj["stitches"]):
        raise ValueError("Changed addresses")
    p = parse_output(compact(obj), "geometry")[0]
    keys = sorted(pair(x.a, x.b) for x in p.stitches)
    cache = {}
    entries = {}
    owners = {}
    for m in ("post", "separate", "measured"):
        e = prior["entries"][prior["owners"][m]]
        cache.setdefault(compact(e["ops"]), m)
    for m in METHODS:
        codes = rules[m]
        ops = (
            sorted(expand(obj, codes), key=lambda op: pair(*op[1:3]))
            if any(codes)
            else [["seam_equal", *k] for k in keys]
        )
        if [pair(*op[1:3]) for op in ops] != keys:
            raise ValueError("Lost seams")
        idx = compact(ops)
        if idx not in cache:
            entries[m] = {"ops": ops, "solution": attempt(p, ops, True, any(codes))}
            cache[idx] = m
        owners[m] = cache[idx]
    return {
        "stream": hashlib.sha256(key).hexdigest(),
        "count": count,
        "hits": hits,
        "n": len(stitches),
        "owners": owners,
        "entries": entries,
    }


def run(data, pred, vec, source, common, out, first):
    names = (
        "predict_completed_pairs",
        "draw_panel_vectors",
        "draw_signed_feed",
        "project_common_start",
    )
    roots = (pred, vec, source, common)
    bundles = [inputs(p, "all", k) for p, k in zip(roots, names, strict=True)]
    (pm, ph), (vm, vh), (sm, sh), (cm, _ch) = bundles
    hashes = [digest(p / "all/done.json") for p in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or vm["small"]
        or pm["paired"] != vm["paired"]
        or sm["pred"] != hashes[0]
        or cm["inputs"] != hashes[1:3]
    ):
        raise ValueError("Changed sources")
    tables = training(data, vm["paired"])
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **{k: v for meta, _ in bundles for k, v in meta["helpers"].items()},
                **signature(
                    (
                        *names,
                        "action_lookup",
                        "panel_interfaces",
                        "anonymous_pattern",
                        "draw_live_address",
                    )
                ),
            },
            "paired": vm["paired"],
            "inputs": hashes,
            "training": digest(data / "protocol.json"),
            "sizes": [len(x) for x in tables],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        b, v, s, c = [
            checked(p, h, i) for p, (_, h) in zip(roots, bundles, strict=True)
        ]
        if (
            v["path"] != b["input"]
            or s["input"] != ph[f]
            or s["base"] != vh[f]
            or c["input"] != [vh[f], sh[f]]
        ):
            raise ValueError("Wrong row")
        z = generate(tables, selected(b["plain"]), v["drafts"]["free"]["drawing"], c)
        row = dict(rank=i, source=stamp, input=[h[f] for _, h in bundles], **z)
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "pred", "vec", "source", "common", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
