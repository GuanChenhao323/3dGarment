"""Enumerate image-conditioned multigraphs from independent supported decisions."""

import argparse
import json
from collections import Counter
from fractions import Fraction
from heapq import heappop, heappush
from itertools import count
from pathlib import Path

from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import evaluate_spatial_contacts as src
from experiments.structure import evaluate_walk as base
from experiments.structure.check_position_archives import verify
from sewable.gen.stitch_program import compact

x = src.x
STUDY = "contact_recombination"
SPEC = Path("docs/contact-recombination.md")
BUDGET = 64
LIMIT = 100000


def pair(a, b):
    return (a, b) if a <= b else (b, a)


def pool(row):
    graphs = {
        compact(v[m]): v[m]
        for v in row["graphs"].values()
        for m in x.METHODS
        if m != "shift"
    }
    if set(row["graphs"]) != set(src.model.ARMS) or not 0 < len(graphs) <= 24:
        raise ValueError("Wrong plans")
    return [graphs[k] for k in sorted(graphs)]


def options(values):
    counts = Counter(values)
    if not counts:
        return [(0, Fraction(1))]
    return [
        (v, Fraction(counts[v], len(values)))
        for v in sorted(counts, key=lambda k: (-counts[k], k))
    ]


def fields(originals):
    samples = [x.unpack(g) for g in originals]
    slots = sorted(set().union(*(s for s, _ in samples)))
    names = {p: options([int(p in s) for s, _ in samples]) for p in slots}
    links = sorted(set().union(*(d.keys() for _, d in samples)))
    votes = {
        k: options([d[k] for s, d in samples if k[0] in s and k[1] in s]) for k in links
    }
    return names, votes


def allowed(votes, a, b):
    return {v for v, _ in votes.get(pair(a, b), [(0, 1)])}


def start(fields):
    score = Fraction(1)
    fixed = {}
    choices = []
    for k, v in fields.items():
        score *= v[0][1]
        if len(v) == 1:
            fixed[k] = v[0][0]
        else:
            choices.append((k, v))
    return score, (fixed, choices, (0,) * len(choices), 0)


def expand(state, score):
    fixed, choices, ids, lo = state
    values = {**fixed, **{k: v[j][0] for (k, v), j in zip(choices, ids, strict=True)}}

    def children():
        for i in range(lo, len(ids)):
            j = ids[i]
            opts = choices[i][1]
            if j + 1 < len(opts):
                nxt = ids[:i] + (j + 1,) + ids[i + 1 :]
                yield score * opts[j + 1][1] / opts[j][1], (fixed, choices, nxt, i)

    return values, children()


def enumerate_plans(originals, restricted, budget=BUDGET, limit=LIMIT):
    names, votes = fields(originals)
    previous = {compact(v) for v in originals}
    heap = []
    serial = count()

    def push(prob, roster, state):
        heappush(heap, (-prob, next(serial), roster, state))

    def add(s, prior):
        if not s:
            return
        likelihood, state = start(
            {k: v for k, v in votes.items() if k[0] in s and k[1] in s}
        )
        push(prior * likelihood, s, state)

    if restricted:
        for roster in sorted({tuple(g["panels"]) for g in originals}):
            prior = Fraction(1)
            for p, v in names.items():
                prior *= dict(v)[int(p in roster)]
            add(roster, prior)
    else:
        score, state = start(names)
        push(score, None, state)
    used = 0
    fresh = []
    first = None
    while (
        heap and used < limit and (first is None or len(previous) + len(fresh) < budget)
    ):
        neg, _, roster, state = heappop(heap)
        used += 1
        values, children = expand(state, -neg)
        for prob, nxt in children:
            push(prob, roster, nxt)
        if roster is None:
            add(tuple(sorted(k for k, v in values.items() if v)), -neg)
            continue
        links = Counter({k: v for k, v in values.items() if v})
        if not links:
            continue
        obj = x.pack(set(roster), links)
        if first is None:
            first = obj
        if compact(obj) not in previous and len(previous) + len(fresh) < budget:
            fresh.append(obj)
    if len({compact(g) for g in fresh}) != len(fresh):
        raise ValueError("Duplicate completion")
    return {
        "pops": used,
        "truncated": int(
            bool(heap) and used == limit and len(previous) + len(fresh) < budget
        ),
        "first": first,
        "fresh": fresh,
    }


def protocol(paired):
    return {
        "plan": digest(SPEC),
        "code": digest(Path(__file__)),
        "generation": src.GEN,
        "training": digest(paired / "paired.json"),
        "reader": digest(Path(x.__file__)),
    }


def rows(root, paired, ids):
    source = verify(root / src.model.STUDY / "execute", src.GEN)
    if digest(paired / "paired.json") != x.PAIRING:
        raise ValueError("Changed split")
    for i in ids:
        original = pool(checked(*source, i))
        yield {
            "rank": i,
            "input": source[1][f"case_{i:03d}.json"],
            "original": original,
            "fixed": enumerate_plans(original, True),
            "free": enumerate_plans(original, False),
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
