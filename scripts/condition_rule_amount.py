"""Use the predicted pre-closure lengths to weight observations in a different-graph pool."""

import argparse
import math
from pathlib import Path

import numpy as np
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_port_stream import checked
from predict_stitch_program import digest, record_json
from read_seam_neighborhoods import SOURCES, decode, features, train
from seam_fragments import signature

SIGMA = math.log(1.1)
MODES = ("amount", "joint")
NAMES = (
    "predict_completed_pairs",
    "draw_panel_vectors",
    "draw_geometry_controls",
    "read_seam_neighborhoods",
)


def observation(lengths, flip):
    a, b = lengths
    if not (min(a, b) >= 0 and math.isfinite(a + b)):
        raise ValueError("Invalid predicted lengths")
    if abs(a - b) <= 1:
        return 0.0
    return math.log(max(a, 0.1) / max(b, 0.1)) * (-1 if flip else 1)


def pool(items, omit):
    data = np.array([(p, g) for s, p, g in items if s != omit], dtype=float).reshape(
        -1, 2, 2
    )
    lab = data[:, :, 0].astype(int)
    val = data[:, :, 1]
    x = np.where(lab[:, 1] == 0, 0, np.where(lab[:, 1] % 2, 1.0, -1.0) * val[:, 1])
    c = lab[:, 1].copy()
    c[(c <= 2) & (val[:, 1] < math.log1p(0.04))] = 0
    return x, ((lab[:, 0], val[:, 0]), (lab[:, 1], val[:, 1]), (c, val[:, 1]))


def center(v, cost):
    if len(v) == 0:
        raise ValueError("No observations for median")
    idx = np.argsort(v)
    w = np.exp(cost.min() - cost[idx])
    s = np.cumsum(w)
    half = 0.5 * s[-1]
    k = int(np.searchsorted(s, half))
    if k + 1 < len(v) and s[k] == half:
        return float((v[idx[k]] + v[idx[k + 1]]) / 2)
    return float(v[idx[k]])


def choose(x, labels, query, flip):
    out = {m: {} for m in MODES}
    cost = 0.5 * ((x - query) / SIGMA) ** 2
    w = np.exp(cost.min() - cost)
    for src, (k, v) in zip(SOURCES, labels, strict=True):
        for m, weights in (("amount", None), ("joint", w)):
            role = int(np.bincount(k, weights=weights, minlength=5).argmax())
            keep = k == role
            amount = center(v[keep], cost[keep]) if role else 0.0
            out[m][src] = decode((role, amount), flip)
    return out


def infer(tables, cache, t, draft, reader):
    group, stitches, slots = features(t)
    if (
        group != reader["group"]
        or stitches != reader["stitches"]
        or stitches != draft["drawing"]["geometry"]["stitches"]
    ):
        raise ValueError("Changed address order")
    old = reader["result"]["excluded"]["neighbor"]["rules"]
    out = {m: {src: [] for src in SOURCES} for m in MODES}
    for i, ((_, keys), lengths) in enumerate(zip(slots, draft["before"], strict=True)):
        for j in (2, 1):
            key, flip, tied = keys[j]
            idx = group, j, key
            if idx not in cache:
                cache[idx] = pool(tables[j].get(key, ()), group)
            x, y = cache[idx]
            if j == 1 or len(x) >= 5:
                break
        decisions = (
            choose(x, y, observation(lengths, flip), flip)
            if len(x) and not tied
            else None
        )
        for src in SOURCES:
            for m in MODES:
                code = decisions[m][src] if decisions else 0
                prior = old[src][i]
                if m == "amount" and (code and code[:2]) != (prior and prior[:2]):
                    raise ValueError("Changed role without joint weighting")
                out[m][src].append(code)
    return out


def run(data, roots, out, first):
    meta, locks = zip(
        *(inputs(d, "all", s) for d, s in zip(roots, NAMES, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta[3]["training"] != digest(data / "protocol.json")
        or meta[2]["archives"][:2] != [digest(p / "all/done.json") for p in roots[:2]]
        or meta[3]["source"][0] != meta[2]["archives"][0]
    ):
        raise ValueError("Wrong training or predictions")
    tables, _ = train(data)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {**meta[3]["helpers"], **signature(NAMES)},
            "training": meta[3]["training"],
            "inputs": [digest(d / "all/done.json") for d in roots],
            "sigma": SIGMA,
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "condition_rule_amount")[1]
    files = {}
    cache = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        pred, vec, ctrl, reader = [
            checked(d, h, i) for d, h in zip(roots, locks, strict=True)
        ]
        hh = [h[f] for h in locks]
        draft = vec["drafts"]["free"]
        if (
            ctrl["input"][:2] != hh[:2]
            or reader["input"][0] != hh[0]
            or bool(reader["result"]) != (draft["drawing"]["status"] == "ok")
        ):
            raise ValueError("Changed cohort")
        rules = (
            infer(tables, cache, selected(pred["plain"]), draft, reader)
            if reader["result"]
            else {}
        )
        record_json(out / f, {"source": stamp, "rank": i, "input": hh, "rules": rules})
        files[f] = digest(out / f)
        if i <= 8 and not first and pilot[f] != files[f]:
            raise ValueError("Different predictions")
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("data", type=Path)
    ap.add_argument("roots", type=Path, nargs=len(NAMES))
    ap.add_argument("out", type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
