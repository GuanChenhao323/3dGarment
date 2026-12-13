"""Freeze greedy image plans on train only, with forced monotone panel correspondences."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anonymous_pattern import CLOSE, END, FREE, NEXT, OPEN, plan
from beam_anonymous import search
from predict_stitch_program import digest, read, record_json
from seam_fragments import signature
from train_pair_readout import backbone


def words(tokens):
    result = []
    ring = []
    for t in tokens:
        if t in (NEXT, END):
            result.append(tuple(ring))
            ring = []
        elif t < OPEN:
            if t != FREE:
                raise ValueError("Unexpected token")
            ring.append(0)
        else:
            ring.append(t - OPEN + 1 if t < CLOSE else 5)
    if ring or not result:
        raise ValueError("Unclosed")
    return result


def common(a, b):
    """Intersection of the pair sets of all maximum-cardinality monotone alignments."""
    prev = [(0, frozenset()) for _ in range(len(b) + 1)]
    for i, u in enumerate(a):
        row = [prev[0]]
        for j, v in enumerate(b):
            choices = [prev[j + 1], row[-1]]
            if u == v:
                n, pairs = prev[j]
                choices.append((n + 1, pairs | {(i, j)}))
            best = max(n for n, _ in choices)
            row.append(
                (best, frozenset.intersection(*(s for n, s in choices if n == best)))
            )
        prev = row
    return dict(sorted(prev[-1][1]))


def partners(tokens):
    names, links, _ = plan(tokens)
    pos = {n: i for i, n in enumerate(names)}
    edges = {}
    for a, b, flip in links:
        for x, y in ((a, b), (b, a)):
            edges[pos[x[0]], x[1]] = (pos[y[0]], y[1], flip)
    return edges


def anchors(truth, guess):
    a, b = words(truth), words(guess)
    mapping = common(a, b)
    x, y = partners(truth), partners(guess)
    keep = []
    for i, j in mapping.items():
        for k, t in enumerate(a[i]):
            if t:
                panel, edge, flip = x[i, k]
                if (mapping.get(panel), edge, flip) != y[j, k]:
                    break
        else:
            keep.append([i, j])
    return keep


def helpers():
    return signature(
        (
            "beam_anonymous",
            "anonymous_pattern",
            "train_pair_readout",
            "train_serial_plain",
            "edge_program",
            "anonymous_model",
            "predict_stitch_program",
        )
    )


@torch.no_grad()
def run(features, data, serial, plain, out, small):
    if not out.resolve().is_relative_to(Path.home().resolve()):
        raise ValueError("Home only")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    net, x, cfg = backbone(features, data, serial, plain, "train")
    with np.load(data / "shapes.npz", allow_pickle=False) as f:
        t, offsets = f["steps"][:, 0], f["offsets"]
    if (
        len(x) != 10000
        or len(offsets) != 10001
        or digest(data / "shapes.npz")
        != read(data / "protocol.json")["files"]["shapes.npz"]
    ):
        raise ValueError("Wrong train archive")
    n = 128 if small else 10000
    out.mkdir(exist_ok=True, parents=True)
    record_json(
        out / "protocol.json",
        {
            "code": digest(Path(__file__)),
            "helpers": helpers(),
            "plain": digest(plain / "done.json"),
            "paired": cfg["paired"],
            "small": small,
            "n": n,
            "width": 1,
            "batch": 64,
        },
    )
    rows = []
    for lo in range(0, n, 64):
        hi = min(n, lo + 64)
        for i, beam in enumerate(search(net, x[lo:hi], 1), lo):
            truth = t[offsets[i] : offsets[i + 1]].tolist()
            guess = beam[0]["actions"] if beam else []
            keep = anchors(truth, guess) if guess and guess != truth else []
            rows.append(
                {
                    "i": i,
                    "actions": guess,
                    "exact": int(guess == truth),
                    "keep": keep,
                    "vertices": sum(len(words(truth)[j]) for j, _ in keep),
                    "panels": len(words(truth)),
                }
            )
        if hi % 1024 == 0:
            print(hi, flush=True)
    if len(rows) != n or not any(v["keep"] for v in rows):
        raise ValueError("No generated context")
    record_json(out / "plans.json", rows)
    counts = {k: sum(v[k] for v in rows) for k in ("exact", "vertices", "panels")}
    counts.update(
        valid=sum(bool(v["actions"]) for v in rows),
        exposed=sum(bool(v["keep"]) for v in rows),
        replaced=sum(len(v["keep"]) for v in rows),
    )
    record_json(
        out / "done.json",
        {
            "source": digest(out / "protocol.json"),
            "plans": digest(out / "plans.json"),
            "counts": counts,
        },
    )
    print("complete", n, counts, flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for k in ("features", "data", "serial", "plain", "out"):
        ap.add_argument(k, type=Path)
    ap.add_argument("--small", action="store_true")
    run(**vars(ap.parse_args()))
