"""Predict complete operation vectors from image neighbors sharing a generated bundle."""

import argparse
import json
import math
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from boundary_bundles import train_rows
from compare_vertex_transfer import inputs
from decode_boundary_bundles import Decoder
from draw_port_stream import checked
from draw_typed_construction import TYPED
from marginal_draw import seal
from partner_flags import normalized
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read
from program_capacity import labels
from read_bundle_roles import emit, named_keys
from redraw_drafts import DRAW
from seam_fragments import signature
from train_amount_selector import receiver, span
from train_pair_readout import backbone
from train_typed_links import label_row

from sewable.gen.stitch_program import expand

FILES = {
    "typed_draw": "plan_typed_links",
    "typed_transfer": "transfer_typed_links",
    "draw": "draw_conditional_links",
}
ARMS = ("typed", "fixed", "joint", "shift")
K = 25


def code(c, r):
    return emit((c - 2 if c > 4 else c, r), 0)


def hits(candidate, target):
    types, logs, sizes = target
    for item, c, t, l in zip(candidate, types, logs, sizes, strict=True):
        if c == 0:
            if item != 0:
                return False
            continue
        if (
            item == 0
            or item[0] != ("ease" if c < 3 else "gather")
            or item[1] != (c - 1) % 2
        ):
            return False
        r = math.exp(t)
        if abs(item[2] - (r - int(c < 3))) * l > 3 * r:
            return False
    return True


def choose(old, types, near):
    candidates = [old]
    eligible = [True]
    for kind, logs, _ in near:
        candidates.append([code(c, v) for c, v in zip(kind, logs, strict=True)])
        eligible.append(kind == types)
    scores = [sum(hits(c, d) for d in near) for c in candidates]
    return tuple(
        candidates[max(ii, key=scores.__getitem__)]
        for ii in ([i for i, ok in enumerate(eligible) if ok], range(len(scores)))
    )


def collect(data, paired, cfg, fit):
    keys, vocab, y, off = train_rows(data, paired, cfg, 10000)
    if json.loads(json.dumps([keys, vocab])) != [fit["keys"], fit["vocab"]] or read(
        data / "protocol.json"
    )["files"]["program.npy"] != digest(data / "program.npy"):
        raise ValueError("Different bundle vocabulary")
    decoder = Decoder(keys, vocab)
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        steps = z["steps"]
        size = span(steps, z["values"])
    lab = np.load(data / "program.npy", allow_pickle=False)
    idx = {k: i for i, k in enumerate(keys)}
    records = defaultdict(list)
    for i, ((a, b), row) in enumerate(zip(pairwise(off), y.numpy(), strict=True)):
        selected = [
            v[j] for v, j in zip(vocab, row - decoder.offsets[:-1], strict=True)
        ]
        start = {}
        cursor = a
        for k, opt in zip(keys, selected, strict=True):
            if len(k) == 1 and opt:
                start[k[0]] = cursor
                cursor += len(opt) + 1
        if cursor != b:
            raise ValueError("Different panel extent")
        for k, types, logs in label_row(keys, selected, steps[a:b, 0], lab[a:b]):
            j = idx[k]
            length = [
                float(size[receiver(k, selected[j], start, pos, c)]) if c else 0.0
                for pos, c in enumerate(types)
            ]
            records[int(row[j])].append((i, (types, logs, length)))
    lookup = {}
    for h, bank in enumerate(fit["bank"]):
        if not bank:
            continue
        ids, rows = zip(*records[h], strict=True)
        counts = defaultdict(int)
        for kind, _, _ in rows:
            counts[kind] += 1
        if counts != {tuple(t): n for t, _, n in bank} or len(ids) != len(set(ids)):
            raise ValueError("Unexpected type counts")
        lookup[h] = (np.array(ids), rows)
    return decoder, lookup


def predict(plan, obj, old, decoder, bank, lookup, dist):
    stitches = obj["stitches"]
    groups = labels(decoder, plan, bank, stitches)
    selected = {
        k: v[i]
        for k, v, i in zip(decoder.keys, decoder.vocab, plan["picks"], strict=True)
        if i
    }
    tags = named_keys(
        {k: v for k, v in selected.items() if len(k) == 1},
        {k: v for k, v in selected.items() if len(k) == 2},
        stitches,
    )
    ranks = [
        next(i for i, (x, y, _) in enumerate(group) if (a, b) == (x, y))
        for _, _, group, a, b in tags
    ]
    out = {k: [None] * len(old) for k in ARMS}
    for h, ix, opts in groups:
        initial = [old[i] for i in ix]
        if opts.count(initial) != 1:
            raise ValueError("Unidentified Typed vector")
        kinds, logs, _ = bank[h][opts.index(initial)]
        base = [code(c, r) for c, r in zip(kinds, logs, strict=True)]
        ids, rows = lookup[h]

        def query(j, ids=ids, rows=rows, base=base, kinds=kinds):
            near = [rows[t] for t in np.argsort(dist[j, ids], kind="stable")[:K]]
            return choose(base, tuple(kinds), near)

        fixed, joint = query(0)
        _, shift = query(1)
        for k, vec in zip(ARMS, (base, fixed, joint, shift), strict=True):
            for i in ix:
                if out[k][i] is not None:
                    raise ValueError("Duplicate operation")
                out[k][i] = vec[ranks[i]]
    if out["typed"] != old or any(None in v for v in out.values()):
        raise ValueError("Changed Typed operations")
    for codes in out.values():
        expand(obj, codes)
    return out


@torch.no_grad()
def run(features, data, serial, plain, paired, root, first):
    private(root)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    src = {k: inputs(root / k, "all", s) for k, s in FILES.items()}
    h = {k: digest(root / k / "all/done.json") for k in FILES}
    fit = root / "typed_fit/all/done.json"
    _, x, cfg = backbone(features, data, serial, plain, "train")
    _, q, cfg2 = backbone(features, data, serial, plain, "val")
    m = src["typed_draw"][0]
    if not (
        cfg == cfg2
        and len(x) == 10000
        and len(q) == 500
        and h["typed_transfer"] == TYPED
        and h["draw"] == DRAW
        and m["fit"] == digest(fit)
        and m["paired"] == cfg["paired"]
        and src["typed_transfer"][0]["sources"]["typed_draw"] == h["typed_draw"]
    ):
        raise ValueError("Wrong archives")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "sources": h,
        "plan": digest(Path("docs/bundle-neighbors.md")),
        "data": digest(data / "protocol.json"),
        "plain": digest(plain / "done.json"),
        "helpers": {
            **m["helpers"],
            **signature(
                (
                    *FILES.values(),
                    "program_capacity",
                    "partner_flags",
                    "train_amount_selector",
                    "train_pair_readout",
                    "read_bundle_roles",
                    "draw_typed_construction",
                    "redraw_drafts",
                    "decode_boundary_bundles",
                )
            ),
        },
    }
    model = read(fit)
    decoder, lookup = collect(data, paired, cfg, model)
    dist = -(normalized(q) @ normalized(x).T).numpy()
    rows = []
    for i in PILOT if first else range(1, 501):
        sig = {k: f[f"case_{i:03d}.json"] for k, (_, f) in src.items()}
        t, p, d = [checked(root / k, f, i) for k, (_, f) in src.items()]
        if not (
            t["input"] == d["input"]
            and p["input"]["typed_draw"] == sig["typed_draw"]
            and p["input"]["draw"] == sig["draw"]
        ):
            raise ValueError("Image mismatch")
        obj = d["drawings"][d["owners"]["joint"]]["free"]["drawing"]["geometry"]
        rules = predict(
            t["plans"]["joint"],
            obj,
            p["rules"]["typed"],
            decoder,
            model["bank"],
            lookup,
            dist[[i - 1, i % 500]],
        )
        rows.append({"rank": i, "input": sig, "rules": rules})
        if i % 100 == 0:
            print("predicted", i, flush=True)
    seal(root / "bundle_neighbors", stamp, rows, first)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
