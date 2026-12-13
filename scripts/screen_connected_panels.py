"""Screen all compatible cuts by predicted counts of cyclic seam masks, without references."""

import argparse
import json
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from audit_connected_access import masks
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_graph_kernel import weights
from predict_stitch_program import digest, read, record_json
from score_anonymous_beam import shape
from seam_fragments import signature
from stitch_topology import contour_key
from swap_connected_panels import library, serialize, substitute
from torch.nn import functional as F
from train_pair_readout import backbone

MODES = ("novel", "mask")


def fit(train, bank, query):
    vocab = {}
    words = []
    known = set()
    for t in train:
        g = shape(t)
        known.add(contour_key(*g))
        words.append([vocab.setdefault(w, len(vocab)) for w in masks(g).values()])
    counts = np.array(
        [np.bincount(r, minlength=len(vocab)) for r in words], dtype=np.float32
    )
    alpha = weights(bank, query)[1]
    pred = alpha.T @ counts
    if not np.isfinite(pred).all():
        raise ValueError("Invalid predictions")
    return pred, words, known


def rank_pairs(ids, sim, db, words, pred):
    pairs = sorted(
        (-float(sim[i]) - float(sim[j]), i, j) for i in ids for j in ids if i != j
    )
    pair_order = {(i, j): k for k, (_, i, j) in enumerate(pairs)}
    alphabet = sorted({v for j in ids for v in words[j]})
    index = {v: k for k, v in enumerate(alphabet)}
    target = pred[alphabet].astype(float)
    groups = {}
    parts = []
    for i in ids:
        seq = np.array([index[v] for v in words[i]])
        total = np.bincount(seq, minlength=len(index))
        for sig, blocks in db[i].items():
            for x in blocks:
                take = np.bincount(seq[list(x.group)], minlength=len(index))
                groups.setdefault(sig, []).append((len(parts), i, take, total - take))
                parts.append((i, x))
    scores = []
    for entries in groups.values():
        p, src, give, keep = map(np.asarray, zip(*entries, strict=True))
        # Drop ||target||². Count interactions exactly even for repeated identical masks.
        left = (keep * keep).sum(1) - 2 * (keep @ target)
        right = (give * give).sum(1) - 2 * (give @ target)
        cost = left[:, None] + right[None, :] + 2 * (keep @ give.T)
        priority = np.array([[pair_order.get((i, j), -1) for j in ids] for i in ids])
        lookup = {v: k for k, v in enumerate(ids)}
        a = np.array([lookup[i] for i in src])
        row, col = np.nonzero(src[:, None] != src[None, :])
        if len(row):
            scores.append((cost[row, col], priority[a[row], a[col]], p[row], p[col]))
    if not scores:
        return parts, [], [], []
    cost, order, host, donor = map(np.concatenate, zip(*scores, strict=True))
    base = (donor, host, order)
    return parts, (host, donor), np.lexsort(base), np.lexsort((*base, cost.round(10)))


def screen(ids, sim, db, words, pred, known, cap=64):
    parts, edges, old, new = rank_pairs(ids, sim, db, words, pred)
    saved = {}

    def collect(order):
        found = set()
        beam = []
        visited = 0
        for k in order:
            visited += 1
            a, b = edges[0][k], edges[1][k]
            i, x = parts[a]
            j, y = parts[b]
            key = (a, y.internal_key)
            if key not in saved:
                saved[key] = None
                swapped = substitute(x, y)
                if swapped is not None:
                    sizes, seams = swapped
                    t = serialize(sizes, seams)
                    if t is not None:
                        graph = contour_key(dict(enumerate(sizes)), seams)
                        if graph not in known:
                            saved[key] = (t, graph)
            if saved[key] is None:
                continue
            t, graph = saved[key]
            if graph in found:
                continue
            if contour_key(*shape(t)) != graph:
                raise ValueError("Candidate changed on serialization")
            found.add(graph)
            beam.append(
                {
                    "actions": t,
                    "host": i,
                    "donor": j,
                    "remove": list(x.group),
                    "insert": list(y.group),
                    "position": visited,
                }
            )
            if len(beam) == cap:
                break
        return {"visited": visited, "beam": beam}

    return {"pairs": len(old), "novel": collect(old), "mask": collect(new)}


@torch.no_grad()
def run(features, data, serial, plain, original, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    meta, h = inputs(original, "all", "propose_connected_panels")
    _, x, cfg = backbone(features, data, serial, plain, "val")
    _, bank, other = backbone(features, data, serial, plain, "train")
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or meta["train"] != digest(data / "protocol.json")
        or cfg != other
        or cfg["paired"] != meta["paired"]
        or read(data / "protocol.json")["files"]["shapes.npz"]
        != digest(data / "shapes.npz")
    ):
        raise ValueError("Wrong sources")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        t = z["steps"][:, 0]
        train = [t[a:b].tolist() for a, b in pairwise(z["offsets"])]
    pred, words, known = fit(train, bank, x)
    sim = F.normalize(x) @ F.normalize(bank).T
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "paired": cfg["paired"],
            "vocab": pred.shape[1],
            "models": [digest(serial / "protocol.json"), digest(plain / "done.json")],
            "helpers": {
                **meta["helpers"],
                **signature(
                    (
                        "propose_connected_panels",
                        "audit_connected_access",
                        "predict_graph_kernel",
                    )
                ),
            },
            "input": digest(original / "all/done.json"),
        },
    )
    stamp = digest(out / "protocol.json")
    pilot = {} if first else inputs(out, "first", "screen_connected_panels")[1]
    files = {}

    @lru_cache(maxsize=256)
    def get(i):
        return library(train[i])

    for i in range(8 if first else 500):
        f = f"case_{i + 1:03d}.json"
        row = checked(original, h, i + 1)
        ids = row["retrieved"]
        results = screen(
            ids, sim[i].tolist(), {j: get(j) for j in ids}, words, pred[i], known
        )
        r = {"source": stamp, "rank": i + 1, "input": h[f], **results}
        record_json(out / f, json.loads(json.dumps(r)))
        files[f] = digest(out / f)
        if not first and i < 8 and pilot[f] != files[f]:
            raise ValueError("Changed pilot")
        if i < 8 or (i + 1) % 20 == 0:
            print(
                i + 1,
                r["pairs"],
                r["novel"]["visited"],
                r["mask"]["visited"],
                flush=True,
            )
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "original", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
