"""Predict all seam instructions while excluding structurally equivalent training drawings."""

import argparse
import hashlib
import math
from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
from action_lookup import addresses, vote
from anonymous_pattern import END, NEXT, name
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_live_address import selected
from draw_port_stream import checked
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from stitch_topology import contour_key

from sewable.gen.stitch_program import compact

SOURCES = ("program", "geometry", "measured4")
KEYS = ("ordered", "symmetric", "neighbor")
PARTITIONS = ("full", "excluded")


def graph_id(sizes, edges):
    key = contour_key(sizes, edges, collapse=True)
    return hashlib.sha256(compact(key).encode()).hexdigest()


def descriptors(sizes, edges):
    mate = {}
    for a, b, f in edges:
        mate[a] = (b, f)
        mate[b] = (a, f)
    rings = {p: bytes((p, i) in mate for i in range(n)) for p, n in sizes.items()}

    def word(x):
        p, i = x
        return rings[p][i:] + rings[p][:i]

    def step(x, d):
        p, i = x
        return p, (i + d) % sizes[p]

    def adjacent(x, y):
        result = []
        for d in (-1, 1):
            local = step(x, d)
            if local not in mate:
                result.append(())
            else:
                z, f = mate[local]
                result.append((word(z), f, z[0] == x[0], z[0] == y[0]))
        return tuple(result)

    def shape(x, y, f):
        join = tuple(
            mate.get(step(x, d)) == (step(y, -d if f else d), f) for d in (-1, 1)
        )
        return (word(x), word(y), f, x[0] == y[0], join), adjacent(x, y), adjacent(y, x)

    for a, b, f in edges:
        yield shape(a, b, f), shape(b, a, f)


def canonical(a, b):
    return (min(a, b), int(b < a), a == b)


def features(t):
    _, stitches, slots = addresses(t)
    sizes = {}
    start = 0
    for i, x in enumerate(t):
        if x in (END, NEXT):
            sizes[name(len(sizes))] = i - start
            start = i + 1
    edges = [(tuple(a), tuple(b), int(f)) for a, b, f in stitches]
    keys = []
    for (pos, side, ctx), (ab, ba) in zip(
        slots, descriptors(sizes, edges), strict=True
    ):
        if (ba if side else ab)[0] != ctx:
            raise ValueError("Different ordered key")
        keys.append(
            (pos, ((ctx, int(side), False), canonical(ab[0], ba[0]), canonical(ab, ba)))
        )
    return graph_id(sizes, edges), stitches, keys


def change(k, flip):
    k = int(k)
    if k not in range(5):
        raise ValueError("Unknown role")
    return 1 + ((k - 1) ^ flip) if k else 0


def convert(item, flip):
    k, x = item
    return change(k, flip), float(x)


def train(data):
    meta = read(data / "protocol.json")
    if meta["pilot"] or any(
        meta["files"][f] != digest(data / f)
        for f in ("shapes.npz", "program.npy", "geometry.npy")
    ):
        raise ValueError("Changed training inputs")
    labels = [np.load(data / (m + ".npy"), allow_pickle=False) for m in SOURCES[:2]]
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        offsets = z["offsets"]
        tokens = z["steps"][:, 0]
    if (
        len(offsets) != 10001
        or offsets[0] != 0
        or offsets[-1] != len(tokens)
        or any(len(y) != len(tokens) for y in labels)
    ):
        raise ValueError("Changed training cohort")
    db = [defaultdict(list) for _ in KEYS]
    cache = {}
    groups = Counter()
    for start, end in pairwise(offsets):
        t = bytes(tokens[start:end].tolist())
        if t not in cache:
            cache[t] = features(list(t))
        group, _, slots = cache[t]
        groups[group] += 1
        for pos, keys in slots:
            pair = [y[start + pos] for y in labels]
            for table, (key, flip, tied) in zip(db, keys, strict=True):
                if not tied:
                    table[key].append(
                        (group, convert(pair[0], flip), convert(pair[1], flip))
                    )
    return db, groups


def decode(label, flip):
    k, x = convert(label, flip)
    if not k:
        return 0
    if k <= 2:
        return ["ease", k - 1, min(0.5, max(0.0, math.expm1(x)))]
    return ["gather", k - 3, min(3.0, max(1.1, math.exp(x)))]


def collective(items, omit):
    pairs = [(p, g) for graph, p, g in items if graph != omit]
    measured = [g for _, g in pairs]
    strict = [
        (0, 0.0) if k in (1, 2) and x < math.log1p(0.04) else (k, x)
        for k, x in measured
    ]
    return len(pairs), (vote([p for p, _ in pairs]), vote(measured), vote(strict))


def infer(tables, group, slots, cache):
    result = {}
    for part in PARTITIONS:
        omit = group if part == "excluded" else None
        counts = [Counter() for _ in KEYS]
        predictions = [{m: [] for m in SOURCES} for _ in KEYS]
        for _, keys in slots:
            decisions = []
            for j, (key, flip, tied) in enumerate(keys):
                if tied:
                    n, labels = 0, ((0, 0.0),) * 3
                else:
                    idx = j, key, omit
                    if idx not in cache:
                        cache[idx] = collective(tables[j].get(key, ()), omit)
                    n, labels = cache[idx]
                if j == 2 and n < 5:
                    codes = decisions[1]
                    counts[j]["backoff"] += 1
                else:
                    codes = [decode(label, flip) for label in labels]
                    counts[j]["tie" if tied else "observed" if n else "missing"] += 1
                decisions.append(codes)
                for m, c in zip(SOURCES, codes, strict=True):
                    predictions[j][m].append(c)
        result[part] = {
            k: {"counts": dict(c), "rules": r}
            for k, c, r in zip(KEYS, counts, predictions, strict=True)
        }
    return result


def run(data, pred, lookup, out, first):
    p, ph = inputs(pred, "all", "predict_completed_pairs")
    l, lh = inputs(lookup, "all", "project_action_lookup")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or l["training"] != digest(data / "protocol.json")
        or l["inputs"][0] != digest(pred / "all/done.json")
        or p["paired"] != l["paired"]
    ):
        raise ValueError("Mixing folds")
    out.mkdir(parents=True, exist_ok=True)
    tables, groups = train(data)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    "action_lookup",
                    "anonymous_pattern",
                    "draw_live_address",
                    "stitch_topology",
                    "panel_interfaces",
                )
            ),
            "paired": p["paired"],
            "training": l["training"],
            "groups": len(groups),
            "source": [digest(r / "all/done.json") for r in (pred, lookup)],
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "read_seam_neighborhoods")[1]
    files = {}
    cache = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        x = checked(pred, ph, i)
        b = checked(lookup, lh, i)
        if b["input"][0] != ph[f]:
            raise ValueError("Unpaired stream")
        row = {"rank": i, "source": stamp, "input": [ph[f], lh[f]], "result": {}}
        if b["stream"] is not None:
            t = selected(x["plain"])
            group, stitches, slots = features(t)
            if (
                hashlib.sha256(addresses(t)[0]).hexdigest() != b["stream"]
                or len(stitches) != b["n"]
            ):
                raise ValueError("Wrong stream")
            result = infer(tables, group, slots, cache)
            if groups[group] == 0 and result["full"] != result["excluded"]:
                raise ValueError("Unseen graph changed")
            row.update(
                group=group, omitted=groups[group], stitches=stitches, result=result
            )
        record_json(out / f, row)
        files[f] = digest(out / f)
        if i <= 8 and not first and files[f] != pilot[f]:
            raise ValueError("Changed pilot")
        if i % 50 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("data", "pred", "lookup", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
