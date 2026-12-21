"""Rank fixed-roster recombinations by training support for panel neighborhoods."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from heapq import heappop, heappush
from itertools import count, islice, zip_longest
from pathlib import Path

from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json
from stitch_topology import structure

from experiments.structure import evaluate_walk as base
from experiments.structure import grade_recombined_contacts as prior
from sewable.gen.stitch_program import compact

model = prior.model
x = model.x
SPEC = Path("docs/rank-recombined.md")
STUDY = "rank_recombined"
METHODS = ("balanced", "degree", "star")
WIDTH = 4096


def options(names, links):
    incident = {k: [] for k in names}
    for (p, q), total in links.items():
        incident[p].append((q, total))
        if p != q:
            incident[q].append((p, total))
    return [
        ((p, sum(n * (1 + (q == p)) for q, n in v)), (p, tuple(sorted(v))))
        for p, v in incident.items()
    ]


def train(paired, n):
    ds = set()
    ss = set()
    for _, _, g in base.rows(paired, "geometry", 0, n):
        for d, s in options(*x.sizes(structure(g))):
            ds.add(d)
            ss.add(s)
    return ds, ss


def cost(obj, support):
    ds, ss = support
    v = options(*x.unpack(obj))
    return (0, sum(a not in ds for a, _ in v), sum(b not in ss for _, b in v))


def stream(roster, votes):
    sub = {k: v for k, v in votes.items() if set(k) <= roster}
    score, state = model.start(sub)
    ticket = count()
    q = [(-score, next(ticket), state)]
    while q:
        neg, _, state = heappop(q)
        values, rest = model.expand(state, -neg)
        links = Counter({k: v for k, v in values.items() if v})
        if links:
            yield x.pack(roster, links), -neg
        for prob, s in rest:
            heappush(q, (-prob, next(ticket), s))


def enumerate_balanced(src, votes):
    rosters = sorted({tuple(g["panels"]) for g in src})
    for step in zip_longest(*(stream(set(s), votes) for s in rosters)):
        yield from (x for x in step if x is not None)


def probability(obj, votes):
    s, c = x.unpack(obj)
    prob = Fraction(1)
    for k, v in votes.items():
        if set(k) <= s:
            prob *= dict(v)[c[k]]
    return prob


def predict(src, support, width=WIDTH):
    _, votes = model.fields(src)
    known = {compact(g): g for g in src}
    generated = dict(known)
    scores = {t: probability(g, votes) for t, g in known.items()}
    examined = 0
    for g, p in islice(enumerate_balanced(src, votes), width):
        examined += 1
        t = compact(g)
        if t in scores and scores[t] != p:
            raise ValueError("Wrong order weight")
        scores[t] = p
        generated[t] = g
    costs = {t: cost(obj, support) for t, obj in generated.items()}
    additions = {}
    best = {}
    remaining = model.BUDGET - len(known)
    for i, m in enumerate(METHODS):
        ranked = sorted(generated, key=lambda t, i=i: (costs[t][i], -scores[t], t))
        best[m] = ranked[0]
        additions[m] = [t for t in ranked if t not in known][:remaining]
    keys = sorted(set(known).union(*additions.values()))
    index = {t: j for j, t in enumerate(keys)}
    return {
        "graphs": [generated[t] for t in keys],
        "first": {m: index[t] for m, t in best.items()},
        "extra": {m: [index[t] for t in values] for m, values in additions.items()},
        "examined": examined,
        "distinct": len(generated),
        "costs": [costs[t] for t in keys],
    }


def protocol(paired):
    h = digest(paired / "geometry.train.jsonl")
    if (
        h != read(paired / "paired.json")["train"]["geometry"]["sha256"]
        or digest(paired / "paired.json") != x.PAIRING
    ):
        raise ValueError("Training drift")
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "training": h,
        "draw": prior.DRAW,
        "source": model.protocol(paired),
    }


def rows(root, paired, ids):
    archive = model.verify(root / model.STUDY, prior.DRAW)
    if read(archive[0] / "protocol.json") != model.protocol(paired):
        raise ValueError("Prediction drift")
    if ids == PILOT:
        predict(checked(*archive, ids[0])["original"], train(paired, 128))
        print("128 training rows checked", flush=True)
    support = train(paired, 10000)
    for i in ids:
        g = checked(*archive, i)
        yield {
            "rank": i,
            "input": archive[1][f"case_{i:03d}.json"],
            **predict(g["original"], support),
        }


def run(root, paired, first, published):
    private(root)
    if first and published:
        raise ValueError("Full replay only")
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(paired)
    if first:
        record_json(out / "protocol.json", stamp)
    else:
        base.check(out, "first")
        if read(out / "protocol.json") != stamp:
            raise ValueError("Changed protocol")
    if published:
        base.check(out, "all")
    part = "first" if first else "all"
    ids = PILOT if first else range(1, 501)
    files = {}
    for i, r in zip(ids, rows(root, paired, ids), strict=True):
        f = out / f"case_{i:03d}.json"
        if i != r["rank"]:
            raise ValueError("Wrong rank")
        obj = json.loads(compact({**r, "source": digest(out / "protocol.json")}))
        if published or (not first and i in PILOT):
            if read(f) != obj:
                raise ValueError("Evidence drift")
        else:
            record_json(f, obj)
        files[f.name] = digest(f)
        if i % 50 == 0:
            print(i, flush=True)
    if not published:
        finish(out, part, files, {})
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("root", "paired"):
        p.add_argument(k, type=Path)
    p.add_argument("--first", action="store_true")
    p.add_argument("--published", action="store_true")
    run(**vars(p.parse_args()))
