"""Image-conditioned joint multiset prediction before any choice of seam endpoints."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from audit_ordered_instructions import annotated
from audit_realized_graphs import named
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import evaluate_spatial_contacts as prior
from experiments.structure import incident_support as support
from sewable.gen.stitch_program import compact

base = support.base
image = support.g.sp.model.image
x = prior.x
STUDY = "typed_pair_decoding"
SPEC = Path("docs/typed-pair-decoding.md")
METHODS = ("coupled", "fixed", "count", "joint", "mode", "shift")


def protocol(features, paired):
    return {
        "model": digest(Path(__file__)),
        "support": digest(Path(support.__file__)),
        "spec": digest(SPEC),
        "reader": image.stamp(features, paired),
        "predict": prior.GEN,
    }


def learn(k, examples):
    n = len(examples)
    active = defaultdict(set)
    pairs = set()
    for i, (names, edges) in enumerate(examples):
        for p in names:
            active[p].add(i)
        pairs.update(edges)
    groups = defaultdict(list)
    for p, q in sorted(pairs):
        groups[tuple(sorted(active[p] & active[q]))].append((p, q))
    trained = {}
    for ids, keys in groups.items():
        columns = []
        sizes = []
        for key in keys:
            obs = [examples[i][1].get(key, ()) for i in ids]
            freq = Counter(obs)
            menu = sorted(freq)
            shape = (len(k) - n, len(menu))
            if len(menu) == 1:
                trained[key] = menu, freq, np.ones(shape)
                continue
            field = {v: i for i, v in enumerate(menu)}
            y = np.eye(len(menu))[[field[v] for v in obs]]
            columns.append(y)
            sizes.append((key, menu, freq))
        if columns:
            values = x.ridge(k, n, np.asarray(ids), np.hstack(columns))
            start = 0
            for key, menu, freq in sizes:
                stop = start + len(menu)
                scores = values[:, start:stop]
                if not np.isfinite(scores).all() or not np.allclose(scores.sum(1), 1):
                    raise ValueError("Invalid indicator regression")
                trained[key] = menu, freq, scores
                start = stop
            if start != values.shape[1]:
                raise ValueError("Missing score")
    return trained


def select(menu, frequency, scores, i, size=None):
    totals = defaultdict(float)
    for state, v in zip(menu, scores[i], strict=True):
        totals[len(state)] += float(v)
    if size is None:
        size = max(sorted(totals), key=lambda k: round(totals[k], 10))
    available = [j for j, b in enumerate(menu) if len(b) == size]
    if not available:
        raise ValueError("Unsupported count")

    def best(pool, row):
        return menu[max(pool, key=lambda j: round(float(scores[row, j]), 10))]

    return {
        "joint": best(range(len(menu)), i),
        "count": best(available, i),
        "shift": best(available, (i + 1) % len(scores)),
        "mode": max((menu[j] for j in available), key=frequency.get),
    }


def pack(names, labels):
    if len(set(names)) != len(names) or any(
        p > q
        or p not in names
        or q not in names
        or not v
        or list(v) != sorted(v)
        or not set(v) <= set(range(5))
        for (p, q), v in labels.items()
    ):
        raise ValueError("Invalid state")
    return {
        "panels": sorted(names),
        "groups": [[p, q, list(v)] for (p, q), v in sorted(labels.items())],
    }


def unpack(obj):
    names = tuple(obj["panels"])
    labels = {(p, q): tuple(v) for p, q, v in obj["groups"]}
    if pack(names, labels) != obj:
        raise ValueError("Invalid inventory")
    return names, labels


def untyped(pair):
    return x.pack(set(pair[0]), {k: len(v) for k, v in pair[1].items()})


def predict(table, i, graphs, plan):
    original = support.bundles(annotated(named(plan), ops=plan["operations"]))
    if untyped(original) != graphs["coupled"]:
        raise ValueError("Wrong Coupled input")
    s, counts = x.unpack(graphs["local"])
    pairs = {m: {} for m in ("joint", "count", "shift", "mode")}
    fixed = {}
    for key, params in sorted(table.items()):
        if key in original[1]:
            fixed[key] = select(*params, i, len(original[1][key]))["count"]
        if not set(key) <= s:
            continue
        for m, v in select(*params, i).items():
            if v:
                pairs[m][key] = v
    if {k: len(v) for k, v in pairs["count"].items()} != counts:
        raise ValueError("Count marginal differs from S27")
    if set(fixed) != set(original[1]):
        raise ValueError("Missing source")
    return {
        "coupled": pack(*original),
        "fixed": pack(original[0], fixed),
        **{k: pack(s, v) for k, v in pairs.items()},
    }


def sources(root, paired):
    plans = support.g.sp.model.inputs(root, paired)
    inputs = support.g.sp.verify(root / prior.model.STUDY / "execute", prior.GEN)
    return plans, inputs


def train(features, paired, tower, cells, n):
    bank = [v for _, v in support.training(paired, n)]
    k = image.kernel(features, tower, cells, n)
    scores = learn(k, bank)
    print("trained", n, len(scores), flush=True)
    if n == 128:
        for v in scores.values():
            for i in range(16):
                select(*v, i)
    elif len(scores) != 202:
        raise ValueError("Wrong training dictionary")
    return scores


def run(features, root, paired, tower, cells, published):
    private(root)
    src, archive = sources(root, paired)
    stamp = protocol(features, paired)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    if not published:
        train(features, paired, tower, cells, 128)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    table = train(features, paired, tower, cells, 10000)
    for part, ids in (("first", PILOT), ("all", range(1, 501))):
        if published:
            base.check(out, part)
        if part == "all":
            base.check(out, "first")
        files = {}
        for i in ids:
            key = f"case_{i:03d}.json"
            plan = checked(*src, i)["plans"]["coupled"]
            obj = json.loads(
                compact(
                    {
                        "rank": i,
                        "input": [src[1][key], archive[1][key]],
                        "source": digest(out / "protocol.json"),
                        "outputs": predict(
                            table,
                            i - 1,
                            checked(*archive, i)["graphs"]["combined"],
                            plan["partners"],
                        ),
                    }
                )
            )
            if published or (part == "all" and i in PILOT):
                if read(out / key) != obj:
                    raise ValueError("Prediction drift")
            else:
                record_json(out / key, obj)
            files[key] = digest(out / key)
            if i % 50 == 0:
                print(i, flush=True)
        if not published:
            finish(out, part, files)
        print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("features", "root", "paired", "tower", "cells"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--published", action="store_true")
    run(**vars(cli.parse_args()))
