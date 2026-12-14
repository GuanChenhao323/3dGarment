"""Transfer optional ease to generated seam addresses using rooted boundary neighborhoods."""

import hashlib
import math
from collections import Counter, defaultdict
from itertools import pairwise
from statistics import median

import numpy as np
from action_lookup import addresses
from add_ease_instructions import fit as fit_lookup
from add_ease_instructions import infer as lookup
from predict_stitch_program import digest, read
from read_seam_neighborhoods import graph_id
from score_anonymous_beam import shape

METHODS = ("lookup", "program", "geometry", "excluded")


def roots(sizes, links):
    """Root each side at a seam edge. No panel names enter a digest."""
    mate = {}
    for a, b, flip in links:
        if a == b or a in mate or b in mate:
            raise ValueError("Duplicate endpoint")
        mate[a] = b, flip
        mate[b] = a, flip
    edges = [(p, i) for p, n in sizes.items() for i in range(n)]
    if not set(mate) <= set(edges):
        raise ValueError("Unknown edge")

    def encode(e):
        if e not in mate:
            return bytes(16)
        other, f = mate[e]
        return bytes([1, int(f), int(e[0] == other[0])]) + bytes(13)

    h = {e: encode(e) for e in edges}
    output = [[] for _ in links]
    for _ in range(4):
        h = {
            (p, i): hashlib.blake2b(
                h[p, i]
                + h[p, (i - 1) % sizes[p]]
                + h[p, (i + 1) % sizes[p]]
                + (h[mate[p, i][0]] if (p, i) in mate else bytes(16)),
                digest_size=16,
            ).digest()
            for p, i in edges
        }
        for slot, (a, b, _) in zip(output, links, strict=True):
            u, v = h[a], h[b]
            if u != v:
                slot.append((min(u, v) + max(u, v), int(v < u)))
    return output


def index(tokens):
    sizes, links = shape(tokens)
    _, _, slots = addresses(tokens)
    return graph_id(sizes, links), [
        (s[0], v) for s, v in zip(slots, roots(sizes, links), strict=True)
    ]


def rule(k, amount, reverse):
    if k not in (0, 1, 2, 3, 4):
        raise ValueError("Missing training label")
    if k >= 3:
        return None
    return (1 + ((int(k) - 1) ^ reverse), float(amount)) if k else (0, 0.0)


def decide(votes, reverse):
    c = Counter(k for k, _ in votes)
    top = max(c.values())
    if c[0] == top or c[1] == c[2]:
        return 0
    side = 1 if c[1] > c[2] else 2
    cap = math.expm1(median(x for k, x in votes if k == side))
    return ["ease", (side - 1) ^ reverse, min(0.5, max(0.0, cap))]


def learn(data, small):
    meta = read(data / "protocol.json")
    if meta["pilot"] or any(
        meta["files"][f] != digest(data / f)
        for f in ("shapes.npz", "program.npy", "geometry.npy")
    ):
        raise ValueError("Training archive changed")
    with np.load(data / "shapes.npz", allow_pickle=False) as z:
        offsets = z["offsets"]
        tokens = z["steps"][:, 0]
    ys = [
        np.load(data / (mode + ".npy"), allow_pickle=False)
        for mode in ("program", "geometry")
    ]
    if (
        len(offsets) != 10001
        or offsets[0] != 0
        or offsets[-1] != len(tokens)
        or any(len(y) != len(tokens) for y in ys)
    ):
        raise ValueError("Expected aligned training rows")
    if small:
        offsets = offsets[:129]
    existing = fit_lookup(
        (tokens[i:j].tolist(), ys[0][i:j]) for i, j in pairwise(offsets)
    )
    cached = {}
    table = defaultdict(list)
    seen = Counter()
    for i, j in pairwise(offsets):
        a = bytes(tokens[i:j].tolist())
        if a not in cached:
            cached[a] = index(list(a))
        group, slots = cached[a]
        seen[group] += 1
        for pos, features in slots:
            for key, flip in features:
                u, v = (rule(*y[i + pos], flip) for y in ys)
                table[key].append((group, u, v))
    return existing, table, seen


def predict(tokens, model):
    existing, table, seen = model
    key, stitches, _ = addresses(tokens)
    _, codes = lookup(
        existing,
        tokens,
        {"n": len(stitches), "stream": hashlib.sha256(key).hexdigest()},
    )
    result = {"lookup": codes}
    group, slots = index(tokens)
    for m in METHODS[1:]:
        proposals = []
        for _, features in slots:
            best = 0
            for k, rev in reversed(features):
                votes = [
                    v
                    for tag, a, b in table.get(k, ())
                    if (m != "excluded" or tag != group)
                    and (v := (b if m == "geometry" else a)) is not None
                ]
                if len(votes) >= 5:
                    best = decide(votes, rev)
                    break
            proposals.append(best)
        result[m] = proposals
    return stitches, result, seen[group]
