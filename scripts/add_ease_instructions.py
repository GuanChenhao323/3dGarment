"""Attach conditional ease rules using only training declarations and generated streams."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from action_lookup import addresses, vote
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_port_stream import checked
from predict_receiver import solve
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature

from sewable.gen.stitch_program import compact

READERS = ("separate", "backoff", "coupled", "measured")
ROOTS = (
    "predict_completed_pairs",
    "draw_signed_feed",
    "draw_geometry_controls",
    "draw_structural_closure",
    "project_action_lookup",
)


def role(k, side):
    if k not in range(3):
        raise ValueError("Expected plain or ease")
    return 0 if k == 0 else 1 + ((int(k) - 1) ^ side)


def fit(rows):
    full = defaultdict(list)
    local = defaultdict(list)
    for tokens, y in rows:
        key, _, slots = addresses(tokens)
        for pos, side, ctx in slots:
            k, v = y[pos]
            if k not in range(5):
                raise ValueError("Invalid label")
            if k >= 3:
                continue
            item = (role(k, side), float(v))
            full[key, pos].append(item)
            local[ctx].append(item)
    return {k: vote(v) for k, v in full.items()}, {k: vote(v) for k, v in local.items()}


def train(data, paired):
    meta = read(data / "protocol.json")
    if (
        meta["pilot"]
        or meta["paired"] != paired
        or any(
            meta["files"][k] != digest(data / k) for k in ("program.npy", "shapes.npz")
        )
    ):
        raise ValueError("Changed training set")
    y = np.load(data / "program.npy", allow_pickle=False)
    with np.load(data / "shapes.npz", allow_pickle=False) as a:
        seq = a["steps"][:, 0]
        offsets = a["offsets"]
    if (
        len(offsets) != 10001
        or offsets[0] != 0
        or offsets[-1] != len(seq)
        or len(seq) != len(y)
    ):
        raise ValueError("Expected 10000 designs")
    return fit((seq[i:j].tolist(), y[i:j]) for i, j in pairwise(offsets))


def infer(tables, tokens, prior):
    full, local = tables
    key, stitches, slots = addresses(tokens)
    if (
        hashlib.sha256(key).hexdigest() != prior["stream"]
        or len(stitches) != prior["n"]
    ):
        raise ValueError("Changed anonymous stream")
    codes = []
    for pos, side, ctx in slots:
        r, v = full.get((key, pos), local.get(ctx, (0, 0.0)))
        codes.append(
            ["ease", role(r, side) - 1, min(0.5, max(0.0, math.expm1(v)))] if r else 0
        )
    return stitches, codes


def entries(s, z, d):
    block = s["paths"]["plain"]
    x = block["entries"].copy()
    for m, t in block["owners"].items():
        x[m] = x[t]
    x["equal"] = z["entries"]["equal"]
    x.update(d["entries"])
    for m, t in d["owners"].items():
        x[m] = x[t]
    return x


def attach(old, codes):
    if any(x and x[0] != "gather" for x in old):
        raise ValueError("Unexpected original type")
    return [x or y for x, y in zip(old, codes, strict=True)]


def generate(tables, b, s, z, d, l):
    if l["stream"] is None:
        if d["entries"] or z["entries"]["equal"]["drawing"]["status"] == "ok":
            raise ValueError("Lost stream")
        return {}
    stitches, codes = infer(tables, selected(b["plain"]), l)
    models = entries(s, z, d)
    result = {}
    cache = {}
    for m in READERS:
        e = models[m]
        if e["drawing"]["geometry"]["stitches"] != stitches:
            raise ValueError("Changed stitch order")
        rules = attach(e["rules"], codes)
        changed = sum(a != v for a, v in zip(e["rules"], rules, strict=True))
        key = compact([e["drawing"], rules])
        if key not in cache:
            cache[key] = (
                solve(e["drawing"], {"independent": rules})["independent"]
                if changed
                else e["solution"]
            )
        result[m] = {"rules": rules, "changed": changed, "solution": cache[key]}
    return result


def run(data, roots, out, first):
    m, locks = zip(
        *(inputs(r, "all", n) for r, n in zip(roots, ROOTS, strict=True)), strict=True
    )
    hashes = [digest(r / "all/done.json") for r in roots]
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or m[4]["training"] != digest(data / "protocol.json")
        or m[3]["inputs"][0] != hashes[0]
        or m[3]["inputs"][2:] != [hashes[1], hashes[2], hashes[4]]
    ):
        raise ValueError("Mixing studies")
    tables = train(data, m[4]["paired"])
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **m[3]["helpers"],
                **signature(
                    (
                        *ROOTS,
                        "predict_receiver",
                        "action_lookup",
                        "free_boundary_lengths",
                    )
                ),
            },
            "inputs": hashes,
            "training": m[4]["training"],
            "paired": m[4]["paired"],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        name = f"case_{i:03d}.json"
        hh = [h[name] for h in locks]
        src = [checked(p, h, i) for p, h in zip(roots, locks, strict=True)]
        if src[3]["input"][0] != hh[0] or src[3]["input"][2:] != [hh[1], hh[2], hh[4]]:
            raise ValueError("Unpaired predictions")
        scores = generate(tables, *src)
        record_json(
            out / name,
            json.loads(
                compact({"source": stamp, "rank": i, "input": hh, "entries": scores})
            ),
        )
        files[name] = digest(out / name)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("roots", type=Path, nargs=len(ROOTS))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
