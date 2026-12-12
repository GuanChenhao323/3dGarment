"""Draw cyclic panels from image and inferred graph using local kernel regression."""

import argparse
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import numpy as np
from decode_image_incidence import MODES
from edge_program import meta
from mate_image_features import load, parts
from predict_stitch_program import digest, read, record_json
from score_stitch_program import ERRORS, parse_output

from sewable.gen.stitch_program import compact
from sewable.gen.train import target_of

K = 12


def blend(xs, w):
    return (
        np.rint(np.average(np.asarray(xs, dtype=float), axis=0, weights=w))
        .astype(int)
        .tolist()
    )


def edge(tokens, w):
    vote = Counter()
    for tok, v in zip(tokens, w, strict=True):
        vote[tok[0]] += v
    kind = max(vote, key=vote.get)
    subset = [i for i, t in enumerate(tokens) if t[0] == kind]
    weights = [w[i] for i in subset]
    if kind == "arc":
        val = float(np.average([tokens[i][1] for i in subset], weights=weights))
        return ["arc", round(val, 1)] if abs(val) >= 0.05 else ["line"]
    if kind not in ("line", "quad", "cubic"):
        raise ValueError("Unsupported curve")
    return [
        kind,
        *[
            blend([tokens[i][k] for i in subset], weights)
            for k in range(1, len(tokens[subset[0]]))
        ],
    ]


def panel(name, candidates, distance):
    ix = np.argsort(distance, kind="stable")[:K]
    # Set the image bandwidth from the local neighborhood. Preserve exact ties.
    d = distance[ix] - distance[ix[0]]
    w = np.exp(-2 * d / max(float(d[-1]), 1e-6))
    ps = [json.loads(candidates[i]) for i in ix]
    verts = blend([p["verts"] for p in ps], w)
    curves = [edge(t, w) for t in zip(*(p["edges"] for p in ps), strict=True)]
    place = blend([p["place"][:3] for p in ps], w) + ps[0]["place"][3:]
    return {"name": name, "verts": verts, "edges": curves, "place": place}


def slots(obj):
    neighbors = defaultdict(dict)
    for a, b, f in obj["stitches"]:
        for src, dst in ((a, b), (b, a)):
            if src[1] in neighbors[src[0]]:
                raise ValueError("Repeated slot")
            neighbors[src[0]][src[1]] = (*dst, f)
    return neighbors


def signature(name, n, neighbors, vocab):
    ids = []
    for i in range(n):
        key = neighbors[name].get(i)
        ids.append(vocab.setdefault(key, len(vocab)))
    return ids


def inventory(path, n):
    grouped = defaultdict(list)
    vocab = {None: 0}
    with path.open() as stream:
        for rank, r in enumerate(islice(map(json.loads, stream), n)):
            if r["split"] != "train":
                raise ValueError("Geometry source")
            obj = json.loads(target_of(r))
            neighbors = slots(obj)
            for p in obj["panels"]:
                name, size = p["name"], len(p["edges"])
                grouped[name, size].append(
                    (rank, signature(name, size, neighbors, vocab), compact(p))
                )
    result = {}
    for key, items in grouped.items():
        ranks, sigs, panels = zip(*items)
        result[key] = np.array(ranks), np.array(sigs), panels
    return result, vocab


def draw(g, table, vocab, d2):
    if g["status"] != "ok":
        return {"status": g["status"]}
    ps = []
    neighbors = slots(g)
    for name, size in sorted(g["sizes"].items()):
        ids, sigs, candidates = table[name, size]
        query = signature(name, size, neighbors, vocab)
        cost = d2[ids] + 2 * np.mean(sigs != query, axis=1)
        ps.append(panel(name, candidates, cost))
    stitches = sorted(g["stitches"])
    obj = {"meta": meta(ps, stitches), "panels": ps, "stitches": stitches}
    text = compact(obj)
    try:
        parse_output(text, "geometry")
    except ERRORS as exc:
        return {"status": "generation_rejected", "reason": str(exc), "geometry": obj}
    return {"status": "ok", "geometry": obj}


def run(paired, features, fit, graphs, out, pilot, method):
    cfg = read(fit / "protocol.json")
    plan = read(graphs / "protocol.json")
    train = paired / "geometry.train.jsonl"
    n = 128 if pilot else 10000
    blocks = [
        digest(p.with_suffix(".json"))
        for s, size in (("train", n), ("val", 128 if pilot else 500))
        for _, p in parts(features, s, size)
    ]
    if (
        cfg["blocks"] != blocks
        or cfg["pilot"] != pilot
        or cfg["paired"] != digest(paired / "paired.json")
        or plan["fit"] != digest(fit / "protocol.json")
        or plan["graphs"] != digest(graphs / "graphs.json")
        or read(paired / "paired.json")["train"]["geometry"]["sha256"] != digest(train)
    ):
        raise ValueError("Different experiment")
    plans = read(graphs / "graphs.json")
    x, v = [load(features, s, pilot) for s in ("train", "val")]
    mean, std = x.mean(0), np.maximum(x.std(0, ddof=1), 0.01)
    x, v = [np.clip((a - mean) / std, -5, 5) for a in (x, v)]
    distance = (
        (v * v).sum(1)[:, None] + (x * x).sum(1)[None, :] - 2 * v @ x.T
    ) / x.shape[1]
    table, vocab = inventory(train, n)
    records = []
    for i, (g, d) in enumerate(zip(plans, distance, strict=True), 1):
        if g["rank"] != i:
            raise ValueError("Rank changed")
        records.append({"rank": i, **draw(g[method], table, vocab, d)})
        if i % 100 == 0:
            print(i, flush=True)
    out.mkdir(exist_ok=False, parents=True)
    record_json(out / "predictions.json", records)
    record_json(
        out / "protocol.json",
        {
            "pilot": pilot,
            "method": method,
            "code": digest(Path(__file__)),
            "graphs": digest(graphs / "protocol.json"),
            "predictions": digest(out / "predictions.json"),
            "k": K,
        },
    )
    print(Counter(r["status"] for r in records))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("paired", "features", "fit", "graphs", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--method", choices=MODES, default="joint")
    run(**vars(parser.parse_args()))
