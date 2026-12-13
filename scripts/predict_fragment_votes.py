"""Generate fixed-size alternative paths from image weights on complementary panel blocks."""

import argparse
import heapq
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import LIMIT, context
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_panel_splices import cuts, logscore
from predict_stitch_program import digest, read, record_json
from probe_opening_bits import canonical
from seam_fragments import signature
from torch.nn.functional import normalize
from train_pair_readout import backbone

METHODS = ("nearest", "product", "conditional")


def library(train):
    unique = {}
    reverse = []
    for s in train:
        k = bytes(canonical(s))
        reverse.append(unique.setdefault(k, len(unique)))
    paths = list(unique)
    left = {}
    right = {}
    states = {}
    links = []
    for k, s in enumerate(paths):
        splits = cuts(s)
        for pos, live in splits:
            u = states.setdefault(live, len(states))
            a = left.setdefault((u, s[:pos]), len(left))
            b = right.setdefault((u, s[pos:]), len(right))
            links.append((k, a, b, u, len(splits)))
    return (
        paths,
        np.asarray(reverse),
        list(left),
        list(right),
        np.asarray(links, dtype=np.int64).T.copy(),
    )


def votes(db, sim):
    paths, reverse, left, right, (k, a, b, u, n) = db
    ids = np.full(len(paths), len(sim), dtype=int)
    order = np.argsort(-sim, kind="stable")
    priority = np.empty_like(order)
    priority[order] = np.arange(len(sim))
    np.minimum.at(ids, reverse, priority)
    source = order[ids]
    rank = ids.argsort().argsort()
    # Each distinct path casts one image-dependent vote shared over its cuts.
    mass = (1 + rank[k] / 8.0) ** -2 / n
    pl, pr, pu = [np.bincount(i, weights=mass) for i in (a, b, u)]

    def best(j, keys):
        priority = np.full(len(keys), len(paths), int)
        np.minimum.at(priority, j, rank[k])
        return rank.argsort()[priority]

    i, j = best(a, left), best(b, right)
    l = np.array([s for s, _ in left])
    r = np.array([s for s, _ in right])
    return (
        source,
        i,
        j,
        l,
        r,
        {
            "nearest": (sim[source[i]], sim[source[j]]),
            "product": (np.log(pl), np.log(pr)),
            "conditional": (np.log(pl) - np.log(pu[l]), np.log(pr)),
        },
    )


def pairs(l, r, x, y):
    # One sorted suffix list for each state. Merge all row maxima.
    order = np.lexsort((-y, r))
    start = np.searchsorted(r[order], l)
    best = x + y[order[start]]
    q = list(zip((-best).tolist(), range(len(l)), start.tolist(), strict=True))
    heapq.heapify(q)
    while q:
        neg, i, j = heapq.heappop(q)
        yield i, int(order[j]), float(-neg)
        j += 1
        if j < len(order) and r[order[j]] == l[i]:
            heapq.heappush(q, (-float(x[i] + y[order[j]]), i, j))


def choose(db, train, known, sim, cap=64):
    _, _, left, right, _ = db
    source, li, ri, l, r, methods = votes(db, sim)
    result = {}
    for m, (x, y) in methods.items():
        found = []
        keys = set()
        for i, j, cost in pairs(l, r, x.astype(float), y.astype(float)):
            prefix = left[i][1]
            suffix = right[j][1]
            s = prefix + suffix
            if len(s) > LIMIT or s in known or s in keys or li[i] == ri[j]:
                continue
            u = int(source[li[i]])
            v = int(source[ri[j]])
            a = len(prefix)
            b = len(train[v]) - len(suffix)
            seq = train[u][:a] + train[v][b:]
            try:
                context(seq)
            except ValueError:
                continue
            if bytes(canonical(seq)) != s or not math.isfinite(cost):
                raise ValueError("Invalid source")
            keys.add(s)
            found.append(
                {
                    "actions": seq,
                    "left": u,
                    "prefix": a,
                    "right": v,
                    "skip": b,
                    "weight": cost,
                }
            )
            if len(found) == cap:
                break
        result[m] = found
    return result


def rank(net, img, extra, plain):
    unique = {}
    for block in (plain, *extra.values()):
        for z in block:
            unique.setdefault(tuple(z["actions"]), len(unique))
    seqs = list(unique)
    vals = []
    for k in range(0, len(seqs), 64):
        vals.extend(logscore(net, img, [list(t) for t in seqs[k : k + 64]]))

    def key(z):
        return vals[unique[tuple(z["actions"])]]

    for rows in extra.values():
        for a in rows:
            a["score"] = key(a)
    return [key(z) for z in plain]


@torch.no_grad()
def run(features, data, serial, plain, pred, guide, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "val")
    _, bank, cfg2 = backbone(features, data, serial, plain, "train")
    pm, pf = inputs(pred, "all", "predict_panel_splices")
    gm, gf = inputs(guide, "all", "guide_openings")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or cfg != cfg2
        or pm["paired"] != cfg["paired"]
        or pm["model"] != digest(plain / "done.json")
        or pm["data"] != digest(data / "protocol.json")
        or digest(data / "shapes.npz")
        != read(data / "protocol.json")["files"]["shapes.npz"]
    ):
        raise ValueError("Wrong archive")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        offsets = f["offsets"]
        steps = f["steps"][:, 0]
    train = [steps[i:j].tolist() for i, j in pairwise(offsets)]
    db = library(train)
    known = set(db[0])
    if len(known) != pm["unique"]:
        raise ValueError("Changed inventory")
    out.mkdir(parents=True, exist_ok=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": {
                **pm["helpers"],
                **gm["helpers"],
                **signature(
                    (
                        "predict_panel_splices",
                        "guide_openings",
                        "compare_vertex_transfer",
                        "draw_port_stream",
                    )
                ),
            },
            "data": pm["data"],
            "paired": cfg["paired"],
            "guide": digest(guide / "all/done.json"),
            "pred": digest(pred / "all/done.json"),
            "counts": [len(known), len(db[2]), len(db[3]), int(db[-1][3].max()) + 1],
        },
    )
    stamp = digest(out / "protocol.json")
    sims = (normalize(x) @ normalize(bank).T).numpy()
    files = {}
    for i in range(8 if first else 500):
        f = f"case_{i + 1:03d}.json"
        b = checked(guide, gf, i + 1)["plain"]["beam"]
        p = checked(pred, pf, i + 1)
        candidates = choose(db, train, known, sims[i])
        if any(len(z) != 64 for z in candidates.values()):
            raise ValueError("Incomplete pool")
        candidates["limited"] = [dict(z) for z in p["beam"]]
        base = rank(net, x[i : i + 1], candidates, b)
        if any(
            abs(a["score"] - z["score"]) > 1e-5
            for a, z in zip(candidates["limited"], p["beam"], strict=True)
        ):
            raise ValueError("Changed likelihood")
        record_json(
            out / f,
            {
                "rank": i + 1,
                "source": stamp,
                "input": pf[f],
                "guide": gf[f],
                "base": base,
                "extra": candidates,
            },
        )
        files[f] = digest(out / f)
        if (i + 1) % 50 == 0:
            print(i + 1, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "pred", "guide", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
