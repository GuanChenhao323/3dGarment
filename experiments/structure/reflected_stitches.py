"""Reflect discrete stitch operands on the generated Height panel loops."""

import argparse
from fractions import Fraction
from itertools import combinations
from pathlib import Path

from audit_realized_graphs import named
from predict_stitch_program import digest, read

from experiments.structure import reflected_vertices as prior

STUDY = "reflected_stitches"
SPEC = Path("docs/reflected-stitches.md")
MODES = ("original", "add", "drop", "exchange")
HEIGHT = "height_draw"
store = prior.source.store


def learn(sizes, lookup):
    names = list(sizes)
    proposals = []
    for i, j in combinations(range(len(names)), 2):
        a, b = names[i], names[j]
        key = (*sorted((a, b)), sizes[a])
        if sizes[a] == sizes[b] and key in lookup:
            proposals.append((lookup[key], i, j))
    return [[names[i], names[j]] for i, j in prior.disjoint(proposals)]


def reflection(sizes, links):
    mapping = {}
    for x, y in links:
        n = sizes[x]
        if n != sizes[y] or x == y:
            raise ValueError("Incompatible loops")
        for j in range(n):
            a, b = (x, j), (y, n - 1 - j)
            if a in mapping or b in mapping:
                raise ValueError("Duplicate reflection")
            mapping[a] = b
            mapping[b] = a
    return mapping


def canonical(x, y, f, op):
    if x == y or f not in (0, 1):
        raise ValueError("Invalid edge pair")
    if x > y:
        x, y = y, x
        if op:
            op = [op[0], 1 - op[1], op[2]]
    return x, y, f, op


def normalize(sizes, rows):
    result = []
    taken = set()
    for a, b, f, op in rows:
        for e in (tuple(a), tuple(b)):
            if e in taken or not 0 <= e[1] < sizes[e[0]]:
                raise ValueError("Endpoint unavailable")
            taken.add(e)
        result.append(canonical(tuple(a), tuple(b), f, op))
    return sorted(result)


def actions(sizes, rows, links):
    r = reflection(sizes, links)
    orig = normalize(sizes, rows)
    taken = {e for x in orig for e in x[:2]}
    insert = []
    discard = []
    exchange = []
    for x in orig:
        a, b, f, op = x
        if a not in r or b not in r:
            exchange.append(x)
            continue
        u, v = r[a], r[b]
        if u not in taken and v not in taken:
            insert.append(canonical(u, v, f, op))
            discard.append(x)
        exchange.append(canonical(u, v, f, op))
    external = {e for x in orig if any(t not in r for t in x[:2]) for e in x[:2]}
    abstain = any(r[e] in external for e in taken & r.keys() if e not in external)
    choices = {
        "original": orig,
        "add": orig + insert,
        "drop": [x for x in orig if x not in discard],
        "exchange": orig if abstain else exchange,
    }
    return {m: normalize(sizes, choices[m]) for m in MODES}, int(abstain)


def predict(h, lookup):
    plan = h["plans"]["height"]
    sizes, stitches = named(plan)
    rows = [(*s, op) for s, op in zip(stitches, plan["operations"], strict=True)]
    links = learn(sizes, lookup)
    choices, abstain = actions(sizes, rows, links)
    return {"sizes": sizes, "links": links, "arms": choices, "abstain": abstain}


def run(root, full, published):
    p = root / prior.fit.STUDY / "all.json"
    if digest(p) != prior.FIT:
        raise ValueError("Different training source")
    lookup = {(a, b, n): (-Fraction(y, k), -k) for a, b, n, y, k in read(p)["rules"]}
    tag = {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "fit": prior.FIT,
        "helper": digest(Path(prior.__file__)),
        "archives": {HEIGHT: prior.source.ARCHIVES[HEIGHT]},
    }
    store.stage(
        root,
        STUDY,
        tag,
        full,
        published,
        lambda i, items, sig: predict(items[0], lookup),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    for k in ("full", "published"):
        p.add_argument("--" + k, action="store_true")
    run(**vars(p.parse_args()))
