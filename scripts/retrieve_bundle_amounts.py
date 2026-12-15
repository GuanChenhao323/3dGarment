"""Select numerical requests from local training contexts using image ranks and a tolerance window."""

import argparse
from collections import defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from action_lookup import addresses
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from read_bundle_roles import emit, flip
from score_stitch_program import parse_output
from seam_fragments import signature
from train_pair_readout import backbone

from sewable.gen.stitch_program import compact

MODES = ("ranked", "uniform", "shifted", "ease_only", "gather_only")


def donors(data, cfg, small):
    meta = read(data / "protocol.json")
    if not (
        meta["paired"] == cfg["paired"]
        and not meta["pilot"]
        and all(
            digest(data / k) == meta["files"][k] for k in ("shapes.npz", "program.npy")
        )
    ):
        raise ValueError("Training split")
    y = np.load(data / "program.npy", allow_pickle=False)
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        t = z["steps"][:, 0]
        offsets = z["offsets"]
    if len(offsets) != 10001 or offsets[0] or offsets[-1] != len(y) or len(y) != len(t):
        raise ValueError("Incomplete source")
    table = defaultdict(list)
    for i, (a, b) in enumerate(pairwise(offsets[:129] if small else offsets)):
        _, _, slots = addresses(t[a:b].tolist())
        for pos, side, ctx in slots:
            k, x = y[a + pos]
            if k:
                role = flip(int(k), side)
                table[ctx, role].append((i, emit((role, float(x)), 0)[2]))
    return {k: prepare(v) for k, v in table.items()}


def prepare(records):
    ids, amounts = zip(*records, strict=True)
    unique, back, counts = np.unique(ids, return_inverse=True, return_counts=True)
    return unique, back, 1.0 / counts[back], np.asarray(amounts, float)


def weights(prepared, sim):
    unique, back, share, _ = prepared
    order = np.argsort(-sim[unique], kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return share / (1.0 + rank[back] / 8.0) ** 2


def window(old, offset, length, prepared, sim):
    # Every training amount t casts weight on candidates p in t +/- 3*(t+offset)/length.
    if length < 0 or not np.isfinite(length):
        raise ValueError("Invalid length")
    t = prepared[3]
    grid = np.unique(np.append(t, old))
    width = 3.0 * (t + offset) / max(1e-12, length)
    left = np.searchsorted(grid, t - width, side="left")
    right = np.searchsorted(grid, t + width, side="right")

    def best(w):
        adds = np.bincount(left, weights=w, minlength=len(grid) + 1)
        ends = np.bincount(right, weights=w, minlength=len(grid) + 1)
        mass = np.cumsum(adds - ends)[:-1]
        candidates = grid[mass >= mass.max() - 1e-10 * max(1.0, w.sum())]
        return float(candidates[np.argmin(np.abs(candidates - old))])

    return (
        best(weights(prepared, sim)),
        best(prepared[2]),
        best(weights(prepared, np.roll(sim, 1))),
    )


def choose(actions, entry, table, sim):
    _, links, slots = addresses(actions)
    obj = entry["drawing"]["geometry"]
    if compact(obj["stitches"]) != compact(links):
        raise ValueError("Wrong drawing")
    p = parse_output(compact(obj), "geometry")[0]
    rules = entry["codes"]["predicted"]
    out = {k: [] for k in MODES}
    support = []
    for (a, b, _), (_, side, ctx), cmd in zip(links, slots, rules, strict=True):
        v = dict.fromkeys(MODES, cmd)
        n = 0
        if cmd:
            kind, donor, x = cmd
            role = flip((1 if kind == "ease" else 3) + donor, side)
            values = table.get((ctx, role))
            if values:
                n = len(values[0])
                receiver = (a, b)[1 - donor]
                length = p.edge(tuple(receiver)).length()
                choices = window(x, int(kind == "ease"), length, values, sim)
                for m, q in zip(MODES[:3], choices, strict=True):
                    v[m] = [kind, donor, q]
                v[kind + "_only"] = v["ranked"]
        for k in MODES:
            out[k].append(v[k])
        support.append(n)
    return out, support


def normalize(x):
    arr = x.numpy().astype(np.float64)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    if not np.all(np.isfinite(arr)) or np.any(norms == 0):
        raise ValueError("Undefined cosine")
    return arr / norms


@torch.no_grad()
def run(features, data, serial, plain, root, out, first):
    torch.set_num_threads(1)
    _, train, cfg = backbone(features, data, serial, plain, "train")
    _, val, other = backbone(features, data, serial, plain, "val")
    dm, df = inputs(root / "draw", "all", "draw_boundary_bundles")
    bm, bf = inputs(root / "blind", "all", "decode_boundary_bundles")
    if not (
        out.resolve().is_relative_to(Path.home().resolve())
        and cfg == other
        and len(train) == 10000
        and len(val) == 500
        and cfg["paired"] == dm["paired"] == bm["paired"]
        and dm["decoded"] == digest(root / "blind/protocol.json")
        and read(root / "fit/protocol.json")["data"] == digest(data / "protocol.json")
        and read(root / "fit/protocol.json")["plain"] == digest(plain / "done.json")
    ):
        raise ValueError("Feature drift")
    if first:
        donors(data, cfg, True)
    table = donors(data, cfg, False)
    train = normalize(train)
    val = normalize(val)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "action_lookup",
                    "anonymous_pattern",
                    "read_bundle_roles",
                    "panel_interfaces",
                    "draw_port_stream",
                    "score_stitch_program",
                    "train_pair_readout",
                )
            ),
            "paired": dm["paired"],
            "draw": digest(root / "draw/all/done.json"),
            "data": digest(data / "protocol.json"),
            "plain": digest(plain / "done.json"),
            "features": cfg["images"],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = None if first else inputs(out, "first", "retrieve_bundle_amounts")[1]
    files = {}
    for i in range(113, 121 if first else 501):
        k = f"case_{i:03d}.json"
        d = checked(root / "draw", df, i)
        b = checked(root / "blind", bf, i)
        if d["input"] != bf[k]:
            raise ValueError("Wrong input")
        entry = d["entries"][d["owners"]["joint"]]
        values, support = choose(
            b["plans"]["joint"]["actions"], entry, table, train @ val[i - 1]
        )
        row = {
            "rank": i,
            "source": stamp,
            "draw": df[k],
            "codes": values,
            "support": support,
        }
        if pilot and i <= 120 and checked(out, pilot, i) != row:
            raise ValueError("Pilot drift")
        record_json(out / k, row)
        files[k] = digest(out / k)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ["features", "data", "serial", "plain", "root", "out"]:
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
