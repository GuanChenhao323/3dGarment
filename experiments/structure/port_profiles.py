"""Predict additional garments by rewarding a new local sewing profile at each slot."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
from direct_gather_mode import finish
from draw_port_stream import checked
from plan_conditional_links import PILOT, private
from predict_stitch_program import digest, read, record_json

from experiments.structure import certify_port_graphs as cert

search = cert.search
model = cert.model
base = cert.base
STUDY = model.STUDY + "/profiles"
SPEC = Path("docs/port-profiles.md")
SOURCE = "7f9c65e9eb8065c6803383b85da0fae42c881469933baaf719d0af6388333b57"


def protocol(features, paired):
    return {
        "code": digest(Path(__file__)),
        "spec": digest(SPEC),
        "src": SOURCE,
        "original": cert.protocol(features, paired),
    }


def feature(p, v, kind):
    if kind == "named":
        return p, tuple(sorted(v))
    if kind != "profile":
        raise ValueError("Unknown feature")
    c = Counter(v)
    return p, c.pop(p, 0), tuple(sorted(c.values()))


def bonus(features, seen):
    return np.fromiter(
        (float(k not in seen) for k in features), float, count=len(features)
    )


def predict(opts, x, bank, typed, prev):
    factors = search.factorize(opts)
    clean = search.prices(x, factors)
    entries = []
    for i, row in enumerate(x):
        z = cert.solve(opts, row, factors, clean[i], bank, typed)
        if prev is not None and z != prev[i]:
            raise ValueError("Original prediction drift")
        if not z["plans"]:
            raise ValueError("Missing original")
        entries.append(z["plans"][0]["plan"])
    result = [{} for _ in entries]
    for kind in ("named", "profile"):
        fs = [feature(p, cert.menus.signature(v), kind) for p, v in opts]
        graphs = [[cert.graph(plan)] for plan in entries]
        for obj, plan in zip(result, entries, strict=True):
            obj[kind] = {"plans": [plan], "nodes": 0, "limits": 0}
        for k in (2, 3, 4):
            scores = x.copy()
            for i, prior in enumerate(graphs):
                seen = {feature(p, v, kind) for g in prior for p, v in g}
                scores[i] += bonus(fs, seen)
            prices = search.prices(scores, factors)
            for i, prior in enumerate(graphs):
                if len(prior) < k - 1:
                    continue
                r = result[i][kind]
                ranked, n, stop = search.search(factors, scores[i], prices[i], k=k)
                r["nodes"] += n
                r["limits"] += int(stop)
                for _, ids in ranked:
                    plan = model.assemble([opts[j] for j in ids], bank, typed)
                    g = cert.graph(plan)
                    if g in prior:
                        continue
                    prior.append(g)
                    r["plans"].append(plan)
                    break
    return result


def run(features, root, paired, tower, cells, first, published):
    private(root)
    out = root / STUDY
    out.mkdir(exist_ok=True)
    stamp = protocol(features, paired)
    src = root / cert.STUDY
    if digest(src / "all/done.json") != SOURCE or read(
        src / "protocol.json"
    ) != cert.protocol(features, paired):
        raise ValueError("Reference list drift")
    base.check(src, "all")
    if first and not published:
        bank, models = model.fit(features, paired, tower, cells, 128)
        for m, (opts, x, _) in models.items():
            predict(opts, x[:1], bank, m == "typed", None)
        record_json(out / "protocol.json", stamp)
    if read(out / "protocol.json") != stamp:
        raise ValueError("Protocol drift")
    if not first:
        base.check(out, "first")
    part = "first" if first else "all"
    if published:
        base.check(out, part)
    ids = PILOT if first else range(1, 501)
    files = read(src / "all/done.json")["files"]
    parents = [checked(src, files, i) for i in ids]
    bank, models = model.fit(features, paired, tower, cells, 10000)
    result = {}
    for m, (opts, x, _) in models.items():
        result[m] = predict(
            opts,
            x[[i - 1 for i in ids]],
            bank,
            m == "typed",
            [r["menus"][m] for r in parents],
        )
        print(m, sum(r[k]["limits"] for r in result[m] for k in r), flush=True)
    hashes = {}
    for t, i in enumerate(ids):
        f = out / f"case_{i:03d}.json"
        z = {
            "rank": i,
            "source": digest(out / "protocol.json"),
            "input": files[f.name],
            "menus": {m: result[m][t] for m in model.ARMS},
        }
        if published or (not first and i in PILOT):
            if read(f) != z:
                raise ValueError("Changed prediction")
        else:
            record_json(f, z)
        hashes[f.name] = digest(f)
    if not published:
        finish(out, part, hashes)
    print(part, digest(out / part / "done.json"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("features", "root", "paired", "tower", "cells"):
        p.add_argument(key, type=Path)
    for label in ("first", "published"):
        p.add_argument("--" + label, action="store_true")
    run(**vars(p.parse_args()))
