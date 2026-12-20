"""Propose whole sewing plans by splicing two retrieved connected subgraphs."""

import argparse
import json
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
from audit_stitch_novelty import records
from fit_stitch_address_table import config
from paired_program_peers import archive
from predict_stitch_program import digest
from seam_fragments import signature
from stitch_topology import contour_key, structure
from visual_gather_votes import FEATURES, PAIRING, features

from sewable.gen.train import target_of

PLAN = Path("docs/connected-donors.md")
MODES = ("distance", "compatible")


def partitions(sizes, links):
    if len(sizes) < 4:
        return
    graph = {p: set() for p in sizes}
    for (p, _), (q, _), _ in links:
        if p != q:
            graph[p].add(q)
            graph[q].add(p)
    edges = sorted((p, q) for p in graph for q in graph[p] if p < q)

    def reach(p):
        seen = {p}
        stack = [p]
        while stack:
            for q in graph[stack.pop()]:
                if q not in seen:
                    stack.append(q)
                    seen.add(q)
        return seen

    start = min(sizes)
    if len(reach(start)) != len(graph):
        return
    for n in (1, 2):
        for cut in combinations(edges, n):
            for p, q in cut:
                graph[p].remove(q)
                graph[q].remove(p)
            a = reach(start)
            if 2 <= len(a) <= len(graph) - 2 and all(
                (p in a) != (q in a) for p, q in cut
            ):
                b = set(sizes) - a
                if reach(min(b)) == b:
                    yield tuple(sorted(a)), tuple(sorted(b))
            for p, q in cut:
                graph[p].add(q)
                graph[q].add(p)


def orient(op, reverse):
    if op == 0:
        return 0
    k, s, v = op
    return [k, int(s) ^ int(reverse), v]


def signature_of(op):
    return (0,) if op == 0 else tuple(op[:2])


def block(plan, names):
    sizes, links, ops = plan
    left = {p: sizes[p] for p in names}
    core = []
    ports = []
    for (a, b, f), op in zip(links, ops, strict=True):
        if a[0] in left and b[0] in left:
            core.append(((a, b, f), op))
        elif (a[0] in left) != (b[0] in left):
            rev = b[0] in left
            u, v = (b, a) if rev else (a, b)
            ports.append((u[0], v[0], int(f), u[1], orient(op, rev)))
    ports.sort()
    return left, core, ports


def port_key(piece, flip=False):
    return tuple(sorted((q, p, f) if flip else (p, q, f) for p, q, f, _, _ in piece[2]))


def join(a, b):
    if (
        a[0].keys() & b[0].keys()
        or not 1 <= len(a[2]) <= 6
        or port_key(a) != port_key(b, True)
    ):
        raise ValueError("Incompatible interface")
    core = a[1] + b[1]
    right = sorted(b[2], key=lambda z: (z[1], z[0], z[2], z[3]))
    conflict = 0
    for (p, q, f, i, op), (u, v, g, j, other) in zip(a[2], right, strict=True):
        if (p, q, f) != (v, u, g):
            raise ValueError("Port mismatch")
        conflict += int(signature_of(op) != signature_of(orient(other, True)))
        core.append((((p, i), (q, j), f), op))
    return (a[0] | b[0], [r for r, _ in core], [o for _, o in core]), conflict


def library(paired):
    rows = []
    ids = set()
    for r in records(paired / "program.train.jsonl"):
        if r["split"] != "train" or r["design_id"] in ids:
            raise ValueError("Training rows required")
        ids.add(r["design_id"])
        x = json.loads(target_of(r))
        rows.append((*structure(x), x["relations"]))
    if len(rows) != 10000:
        raise ValueError("Training coverage")
    return rows


def make_reader(bank):
    @lru_cache(maxsize=512)
    def pieces(i):
        plan = bank[i]
        out = []
        for sides in partitions(*plan[:2]):
            for names in sides:
                z = block(plan, names)
                if len(z[2]) <= 6:
                    out.append(z)
        return out

    return pieces


def propose(bank, pieces, neighbors):
    options = []
    seen = defaultdict(list)
    for j, src in enumerate(neighbors[:32]):
        for k, b in enumerate(pieces(src)):
            for i, h, a in seen[port_key(b, True)]:
                if a[0].keys() & b[0].keys():
                    continue
                _, conflict = join(a, b)
                options.append((i + j, j, i, h, k, conflict))
        for k, b in enumerate(pieces(src)):
            seen[port_key(b)].append((j, k, b))
    base = {contour_key(*bank[i][:2]) for i in neighbors[:32]}
    result = {"neighbors": neighbors, "pairs": len(options)}
    for m in MODES:
        keys = set(base)
        selected = []
        for _, j, i, h, k, d in sorted(
            options, key=lambda z: (m == "compatible" and z[-1] > 0, z)
        ):
            plan, _ = join(pieces(neighbors[i])[h], pieces(neighbors[j])[k])
            key = contour_key(*plan[:2])
            if key not in keys:
                keys.add(key)
                selected.append([i, h, j, k, d])
                if len(selected) == 32:
                    break
        result[m] = selected
    return result


def run(feat, paired, root, first):
    training = config(paired)
    if training["paired"] != PAIRING:
        raise ValueError("Feature pairing")
    stamp = {
        "code": digest(Path(__file__)),
        "code_name": Path(__file__).name,
        "plan": digest(PLAN),
        "features": FEATURES,
        "training": training,
        "helpers": signature(
            (
                "paired_program_peers",
                "visual_gather_votes",
                "stitch_topology",
                "audit_stitch_novelty",
            )
        ),
    }
    train, val = features(feat)
    bank = library(paired)
    pieces = make_reader(bank)
    ranks = np.argsort(-(val @ train.T), kind="stable")[:, :64]

    def one(i, name):
        return propose(bank, pieces, ranks[i - 1].tolist())

    out = root / "connected_donors"
    archive(out, stamp, first, one)
    print(digest(out / ("first" if first else "all") / "done.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("feat", "paired", "root"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    run(**vars(p.parse_args()))
