"""Independent, image-only regression to unordered structural features. No validation labels."""

import argparse
import math
from collections import Counter
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch
from compare_vertex_transfer import inputs
from direct_gather_mode import finish
from draw_port_stream import checked
from predict_panel_paths import sources
from predict_stitch_program import digest, read, record_json
from probe_opening_bits import canonical
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from score_anonymous_beam import shape
from seam_fragments import signature
from train_pair_readout import backbone

POLICIES = ("native", "neighbor", "ridge", "hybrid")
REG = 0.1


def rotate(v, i):
    return v[i:] + v[:i]


def features_of(graph):
    # Prefix counts embed a histogram by threshold indicators. Repeated panels count.
    sizes, seams = graph
    used = {q for a, b, _ in seams for q in (a, b)}
    if not seams or len(used) != 2 * len(seams):
        raise ValueError("Invalid incidence")
    words = {p: bytes(int((p, i) in used) for i in range(n)) for p, n in sizes.items()}
    rings = [min(rotate(v, i) for i in range(len(v))) for v in words.values()]
    edges = []
    coarse = []
    for a, b, f in seams:
        ends = sorted(rotate(words[p], i) for p, i in (a, b))
        edges.append((*ends, int(f), a[0] == b[0]))
        coarse.append((*sorted(sum(t) for t in ends), int(f), a[0] == b[0]))
    for k, v in enumerate((rings, coarse, edges)):
        scale = 1 / math.sqrt(3 * len(v))
        for descr, n in Counter(v).items():
            for j in range(n):
                yield (k, descr, j), scale


def weights(x, y):
    # The train Gram matrix is independent of query features.
    a, b = [torch.nn.functional.normalize(v).numpy() for v in (x, y)]
    sim = a @ b.T
    ids = np.argsort(-sim, axis=0, kind="stable")[:32]
    nn = np.zeros_like(sim)
    mass = (1 + np.arange(32) / 8) ** -2
    nn[ids, np.arange(len(b))] = (mass / mass.sum())[:, None]
    gram = np.asfortranarray(a @ a.T)
    gram -= 1
    gram *= 2
    np.exp(gram, out=gram)
    gram.flat[:: len(a) + 1] += REG
    kernel = np.exp(2 * (sim - 1))
    alpha = cho_solve(cho_factor(gram, lower=True, overwrite_a=True), kernel)
    if not np.isfinite(alpha).all():
        raise ValueError("Nonfinite weights")
    return nn, alpha


def fit(seq, x, y):
    vocab = {}
    ids = []
    values = []
    ptr = [0]
    for a in seq:
        for k, v in features_of(shape(a)):
            ids.append(vocab.setdefault(k, len(vocab)))
            values.append(v)
        ptr.append(len(ids))
    if len(seq) != len(x):
        raise ValueError("Training order mismatch")
    mat = sparse.csr_matrix((values, ids, ptr), shape=(len(x), len(vocab)))
    pred = np.stack([mat.T @ w for w in weights(x, y)], axis=-1)

    @lru_cache(maxsize=8192)
    def encode(t):
        keys = [(vocab[k], v) for k, v in features_of(shape(t)) if k in vocab]
        if not keys:
            return np.zeros(0, int), np.zeros(0)
        j, s = zip(*keys, strict=True)
        return np.array(j), np.array(s)

    def rank(i, t):
        j, s = encode(bytes(canonical(t)))
        return (s @ pred[j, i]).tolist()

    return rank, len(vocab)


def paths(g, v, d, r):
    raw = sources(g, v, d)
    return raw + [(p["native"], p["actions"]) for p in r["paths"]["typed"]], len(raw)


def select(scores, n):
    out = {}
    for mode, lim in (("old", n), ("expanded", len(scores))):
        x = scores[:lim]
        for k, fn in zip(
            POLICIES,
            (lambda r: r[0], lambda r: r[1], lambda r: r[2], lambda r: r[0] + r[2]),
            strict=True,
        ):
            out[k + "_" + mode] = max(range(lim), key=lambda j: (fn(x[j]), x[j][0]))
    return out


def run(features, data, serial, plain, guide, votes, draw, pred, out, first):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, x, cfg = backbone(features, data, serial, plain, "train")
    _, y, c = backbone(features, data, serial, plain, "val")
    names = (
        "guide_openings",
        "predict_fragment_votes",
        "draw_fragment_votes",
        "predict_panel_paths",
    )
    roots = [guide, votes, draw, pred]
    meta, h = zip(
        *(inputs(p, "all", k) for p, k in zip(roots, names, strict=True)), strict=True
    )
    if (
        not out.resolve().is_relative_to(Path.home().resolve())
        or c != cfg
        or len(x) != 10000
        or len(y) != 500
        or meta[0]["train"] != cfg["images"]
        or meta[1]["data"] != digest(data / "protocol.json")
        or meta[3]["inputs"] != [digest(p / "all/done.json") for p in roots[:3]]
        or read(data / "protocol.json")["files"]["shapes.npz"]
        != digest(data / "shapes.npz")
    ):
        raise ValueError("Wrong split")
    with np.load(data / "shapes.npz", allow_pickle=False) as a:
        steps = a["steps"][:, 0]
        seq = [steps[i:j].tolist() for i, j in pairwise(a["offsets"])]
    # Always fit the same estimator, independent of the number of rows to save.
    rank, size = fit(seq, x, y)
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": signature(
                (
                    *names,
                    "score_anonymous_beam",
                    "probe_opening_bits",
                    "train_pair_readout",
                    "anonymous_pattern",
                )
            ),
            "n": len(x),
            "vocab": size,
            "regularization": REG,
            "images": cfg["images"],
            "paired": cfg["paired"],
            "inputs": [digest(p / "all/done.json") for p in roots],
        },
    )
    stamp = digest(out / "protocol.json")
    files = {}
    for i in range(1, 9 if first else 501):
        f = f"case_{i:03d}.json"
        records = [checked(p, l, i) for p, l in zip(roots, h, strict=True)]
        hh = [l[f] for l in h]
        if records[-1]["input"] != hh[:3]:
            raise ValueError("Changed paths")
        pool, n = paths(*records)
        scores = [[v, *rank(i - 1, a)] for v, a in pool]
        picks = select(scores, n)
        j = records[-1]["picks"]["typed"]
        if picks["native_old"] != 0 or picks["native_expanded"] != (
            0 if j < 0 else n + j
        ):
            raise ValueError("Changed selection")
        record_json(
            out / f,
            {
                "rank": i,
                "input": hh,
                "source": stamp,
                "n": n,
                "scores": scores,
                "picks": picks,
            },
        )
        files[f] = digest(out / f)
        if i % 100 == 0:
            print(i, flush=True)
    finish(out, "first" if first else "all", files)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in (
        "features",
        "data",
        "serial",
        "plain",
        "guide",
        "votes",
        "draw",
        "pred",
        "out",
    ):
        ap.add_argument(k, type=Path)
    ap.add_argument("--first", action="store_true")
    run(**vars(ap.parse_args()))
