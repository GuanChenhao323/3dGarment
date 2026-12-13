"""Swap only predicted amount vectors on identical generated actions and roles."""

import argparse
import hashlib
import json
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_port_stream import checked
from generated_amounts import exchange, fit, group, prior
from panel_interfaces import canonical
from predict_stitch_program import digest, read, record_json
from run_free_boundary import attempt
from score_stitch_program import parse_output
from seam_fragments import signature

from sewable.gen.stitch_program import compact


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
    return fit((seq[i:j].tolist(), y[i:j]) for i, j in pairwise(offsets))


def project(t, v, ops, old, peers, table):
    d = v["drafts"]["free"]["drawing"]
    guesses = {"own": ops}
    hits = [0, 0, 0]
    if d["status"] == "ok":
        guesses["median"], hits = prior(t, ops, table)
        p = parse_output(compact(d["geometry"]), "geometry")[0]
    else:
        if ops:
            raise ValueError("Rules for rejected shape")
        guesses["median"] = ops
    for j, other in peers:
        guesses[str(j)] = exchange(ops, other)
    cache = {}
    owners = {}
    entries = {}
    for m, x in guesses.items():
        idx = compact(x)
        if idx not in cache:
            cache[idx] = m
            entries[m] = {
                "ops": x,
                "solution": old if m == "own" else attempt(p, x, True, True),
            }
        owners[m] = cache[idx]
    return {
        "owners": owners,
        "entries": entries,
        "hits": hits,
        "peers": [j for j, _ in peers],
    }


def run(data, pred, vec, common, lookup, out, first):
    roots = [pred, vec, common, lookup]
    names = (
        "predict_completed_pairs",
        "draw_panel_vectors",
        "project_common_start",
        "project_action_lookup",
    )
    meta, locks = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    hashes = [digest(p / "all/done.json") for p in roots]
    lm = meta[-1]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or lm["inputs"] != [hashes[0], *meta[2]["inputs"], hashes[2]]
        or lm["inputs"][1] != hashes[1]
        or lm["training"] != digest(data / "protocol.json")
    ):
        raise ValueError("Changed drawings or training labels")
    table = training(data, lm["paired"])
    groups = defaultdict(list)
    cases = {}
    for i in range(1, 501):
        f = f"case_{i:03d}.json"
        b, c, l = [checked(roots[h], locks[h], i) for h in (0, 2, 3)]
        hh = [h[f] for h in locks]
        if l["input"] != [hh[0], *c["input"], hh[2]] or c["input"][0] != hh[1]:
            raise ValueError("Archive mismatch")
        t = selected(b["plain"])
        if (
            l["stream"] is not None
            and hashlib.sha256(bytes(canonical(t))).hexdigest() != l["stream"]
        ):
            raise ValueError("Stream mismatch")
        entry = c["entries"][c["owners"]["separate"]]
        x = entry["ops"]
        key = group(l["stream"], x, i)
        groups[key].append((i, x))
        cases[i] = (t, key, entry, hh, b["input"])
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**lm["helpers"], **signature((*names, "generated_amounts"))},
            "inputs": hashes,
            "paired": lm["paired"],
            "training": lm["training"],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        t, key, e, hh, path = cases[i]
        v = checked(vec, locks[1], i)
        if v["path"] != path:
            raise ValueError("Wrong generation")
        z = project(t, v, e["ops"], e["solution"], groups[key], table)
        row = {"rank": i, "source": stamp, "input": hh, **z}
        f = f"case_{i:03d}.json"
        record_json(out / f, json.loads(compact(row)))
        files[f] = digest(out / f)
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "pred", "vec", "common", "lookup", "out"):
        ap.add_argument(name, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
